from flask import Flask, render_template, request, redirect, url_for, session, flash
import scipy.io as sio
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator
import re
import io
import base64
import os
import uuid
from werkzeug.utils import secure_filename
from extras import demo_file, csv_text

app = Flask(__name__)
app.json.sort_keys = False
app.secret_key = os.environ.get("FLASK_SECRET_KEY", "local-development-key")
UPLOAD_FOLDER = os.path.join(app.instance_path, "uploads")
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

# Behavioral event codes used by these MATLAB experiments.
ODOR_ON, ODOR_OFF, REWARD, TRIAL_END = 23, 24, 27, 18

PALETTE = {
    # Rainbow colors
    "red":       ("Red", "#DC3545"),
    "orange":    ("Orange", "#F28C28"),
    "yellow":    ("Yellow", "#E5B800"),
    "lime":      ("Lime", "#8CBF26"),
    "green":     ("Green", "#239B56"),
    "teal":      ("Teal", "#159A9C"),
    "blue":      ("Blue", "#3276C3"),
    "indigo":    ("Indigo", "#5145A6"),
    "purple":    ("Purple", "#913DB5"),
    "pink":      ("Pink", "#D65A94"),

    # Additional shades
    "burgundy":  ("Burgundy", "#8C2946"),
    "brown":     ("Brown", "#94613C"),
    "sage":      ("Sage", "#83A68B"),
    "sky":       ("Sky Blue", "#63B3ED"),
    "lavender":  ("Lavender", "#AC91D6"),
    "slate":     ("Slate", "#64748B"),
    "black":     ("Black", "#252525"),
}
PLOT_OPTIONS = [("raster", "Raster plot"), ("licks", "Licks per trial"),
                ("rewards", "Rewards per trial"),
                ("anticipatory", "Anticipatory licks per trial")]
TOTAL_OPTIONS = [("total_licks", "Total licks"), ("total_rewards", "Total rewards"),
                 ("total_anticipatory", "Total anticipatory licks")]


def trial_names_from(data):
    names = [key for key in data if re.fullmatch(r"Trial\d+", key)]
    return sorted(names, key=lambda key: int(key[5:]))


def scalar(value, label):
    arr = np.asarray(value).squeeze()
    if arr.size != 1:
        raise ValueError(f"{label} must be a single value.")
    return float(arr)


def inspect_file(path):
    """Read metadata only; do not perform the analysis here."""
    data = sio.loadmat(path, simplify_cells=True)
    names = trial_names_from(data)
    if not names:
        raise ValueError("No Trial1, Trial2, etc. variables were found.")

    condition_values, sample_intervals, odor_durations = [], [], []
    for name in names:
        trial = data[name]
        if "Condition" in trial:
            condition_values.append(int(scalar(trial["Condition"], f"{name} Condition")))
        sample_intervals.append(scalar(trial["AnalogData"]["SampleInterval"], f"{name} SampleInterval"))
        codes = np.ravel(trial["BehavioralCodes"]["CodeNumbers"]).astype(int)
        times = np.ravel(trial["BehavioralCodes"]["CodeTimes"]).astype(float)
        on, off = times[codes == ODOR_ON], times[codes == ODOR_OFF]
        if len(on) and len(off) and off[0] > on[0]:
            odor_durations.append((off[0] - on[0]) / 1000)

    if condition_values and len(condition_values) != len(names):
        raise ValueError("The Condition field is missing from some trials but present in others.")
    ids = sorted(set(condition_values)) if condition_values else [1]
    counts = {str(cid): (condition_values.count(cid) if condition_values else len(names)) for cid in ids}
    return {
        "trial_count": len(names), "condition_ids": ids, "condition_counts": counts,
        "sample_interval_ms": float(np.median(sample_intervals)),
        "odor_duration_s": float(np.median(odor_durations)) if odor_durations else None,
        "condition_field_present": bool(condition_values),
    }


def read_trial_common(trial, name, condition_id, iti_seconds):
    """Read shared raw signals. The two analysis pipelines apply their own rules below."""
    analog = trial["AnalogData"]
    dt_ms = scalar(analog["SampleInterval"], f"{name} SampleInterval")
    if dt_ms <= 0:
        raise ValueError(f"{name}: sampling interval must be positive.")
    signal = np.ravel(analog["Button"]["Btn1"]) > 0
    rising = np.where(np.diff(np.r_[False, signal].astype(int)) == 1)[0]
    lick_ms = rising * dt_ms
    recording_end_ms = (len(signal) - 1) * dt_ms

    behavior = trial["BehavioralCodes"]
    codes = np.ravel(behavior["CodeNumbers"]).astype(int)
    times = np.ravel(behavior["CodeTimes"]).astype(float)
    on_events = times[codes == ODOR_ON]
    off_events = times[codes == ODOR_OFF]
    if not len(on_events):
        raise ValueError(f"{name}: odor-on event code {ODOR_ON} is missing.")
    odor_on_ms = float(on_events[0])

    # Match the MATLAB scripts: take the LAST code-18 occurrence, then
    # use it only if it occurs after odor onset; otherwise use recording end.
    end_indices = np.where(codes == TRIAL_END)[0]
    if len(end_indices) and times[end_indices[-1]] > odor_on_ms:
        trial_end_ms = min(float(times[end_indices[-1]]), recording_end_ms)
    else:
        trial_end_ms = recording_end_ms

    analysis_end_ms = trial_end_ms - iti_seconds * 1000.0
    if analysis_end_ms <= odor_on_ms:
        raise ValueError(
            f"{name}: ITI {iti_seconds:g}s leaves no behavioral period after odor onset. "
            "Check the ITI and trial-end timing."
        )

    odor_off_ms = float(off_events[0]) if len(off_events) else None
    if odor_off_ms is not None and odor_off_ms <= odor_on_ms:
        odor_off_ms = None

    return {
        "name": name, "number": int(name[5:]), "condition": condition_id,
        "lick_times_ms": lick_ms, "codes": codes, "odor_on_ms": odor_on_ms,
        "odor_off_ms": odor_off_ms, "trial_end_ms": trial_end_ms,
        "analysis_end_ms": analysis_end_ms,
    }


def analyze_single_condition(data, names, condition_id, iti_seconds):
    """Pipeline A: follows the original single-condition MATLAB analysis."""
    trials = [read_trial_common(data[name], name, condition_id, iti_seconds) for name in names]
    for trial in trials:
        start, end = trial["odor_on_ms"], trial["analysis_end_ms"]
        trial["lick_count"] = int(np.sum((trial["lick_times_ms"] >= start) & (trial["lick_times_ms"] < end)))
        trial["reward_count"] = int(np.sum(trial["codes"] == REWARD))
        # Anticipatory response is odor ON through odor OFF, as defined for this project.
        off = trial["odor_off_ms"]
        trial["anticipatory_count"] = (int(np.sum((trial["lick_times_ms"] >= start) &
                                                   (trial["lick_times_ms"] < min(off, end))))
                                       if off is not None else None)
    return trials


def analyze_interleaved_conditions(data, names, condition_ids, iti_seconds):
    """Pipeline B: follows the original interleaved-condition MATLAB analysis."""
    trials = []
    for name in names:
        trial = data[name]
        if "Condition" not in trial:
            raise ValueError(f"{name}: Condition field is required for interleaved analysis.")
        cid = int(scalar(trial["Condition"], f"{name} Condition"))
        trials.append(read_trial_common(trial, name, cid, iti_seconds))

    for trial in trials:
        start, end = trial["odor_on_ms"], trial["analysis_end_ms"]
        off = trial["odor_off_ms"]
        if off is None:
            raise ValueError(f"{trial['name']}: odor-off event code {ODOR_OFF} is required for the interleaved binge analysis.")
        trial["anticipatory_count"] = int(np.sum((trial["lick_times_ms"] >= start) &
                                                  (trial["lick_times_ms"] < min(off, end))))
        # In the interleaved MATLAB analysis, binge licks start at odor OFF;
        # anticipatory licks are counted separately from odor ON to odor OFF.
        trial["lick_count"] = int(np.sum((trial["lick_times_ms"] >= off) &
                                         (trial["lick_times_ms"] < end)))
        trial["reward_count"] = int(np.sum(trial["codes"] == REWARD))

    found = sorted({trial["condition"] for trial in trials})
    if found != condition_ids:
        raise ValueError("Condition IDs changed between inspection and analysis. Please upload the file again.")
    return trials


def figure_image(fig):
    buffer = io.BytesIO()
    fig.savefig(buffer, format="png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    buffer.seek(0)
    return base64.b64encode(buffer.read()).decode("ascii")


def raster_plot(condition_trials, all_trials, color, label, pre_seconds):
    fig, ax = plt.subplots(figsize=(10, max(4, min(12, 2 + len(condition_trials) * 0.12))))
    max_post = 0.0
    # Original trial order is retained. Baseline is taken from the immediately previous trial,
    # even when that previous trial belongs to another condition.
    by_number = {trial["number"]: trial for trial in all_trials}
    for row, trial in enumerate(condition_trials, start=1):
        previous = by_number.get(trial["number"] - 1)
        if previous is not None:
            pre = (previous["lick_times_ms"] - previous["trial_end_ms"]) / 1000
            pre = pre[(pre >= -pre_seconds) & (pre < 0)]
            if len(pre):
                ax.plot(pre, np.full(len(pre), row), "o", color=color, markersize=3, linestyle="none")

        # Current trial: odor onset through trial end minus the user-defined ITI.
        post = (trial["lick_times_ms"] - trial["odor_on_ms"]) / 1000
        post_end = (trial["analysis_end_ms"] - trial["odor_on_ms"]) / 1000
        post = post[(post >= 0) & (post < post_end)]
        if len(post):
            ax.plot(post, np.full(len(post), row), "o", color=color, markersize=3, linestyle="none")
        max_post = max(max_post, post_end)

    durations = [(t["odor_off_ms"] - t["odor_on_ms"]) / 1000 for t in condition_trials
                 if t["odor_off_ms"] is not None]
    ax.axvline(0, color="red", linestyle="--", label="Odor ON")
    if durations:
        ax.axvline(float(np.median(durations)), color="red", linestyle=":", label="Odor OFF")
    ax.set_xlim(-pre_seconds, max(max_post, 0.1))
    ax.xaxis.set_major_locator(MultipleLocator(5))
    ax.set_ylim(len(condition_trials) + 0.5, 0.5)
    stride = max(1, int(np.ceil(len(condition_trials) / 30)))
    ticks = list(range(1, len(condition_trials) + 1, stride))
    ax.set_yticks(ticks)
    ax.set_yticklabels([str(condition_trials[i - 1]["number"]) for i in ticks])
    ax.set_xlabel("Time from odor onset (s)")
    ax.set_ylabel("Original trial number")
    ax.set_title(f"{label} — Lick raster")
    ax.grid(True, alpha=0.2)
    ax.legend()
    return figure_image(fig)


def trial_plot(condition_trials, key, color, label, title, ylabel):
    fig, ax = plt.subplots(figsize=(9, 4.5))
    pairs = [(t["number"], t[key]) for t in condition_trials if t[key] is not None]
    if pairs:
        x, y = zip(*pairs)
        ax.plot(x, y, "-o", color=color, markerfacecolor=color, markersize=4, linewidth=1)
    else:
        ax.text(0.5, 0.5, "No valid data", ha="center", va="center", transform=ax.transAxes)
    ax.set_xlabel("Trial number")
    ax.set_ylabel(ylabel)
    ax.set_title(f"{label} — {title}")
    ax.set_ylim(bottom=0)
    ax.grid(True, alpha=0.25)
    return figure_image(fig)


def total_plot(summaries, key, title, ylabel):
    fig, ax = plt.subplots(figsize=(max(6, len(summaries) * 2.2), 4.5))
    bars = ax.bar([x["name"] for x in summaries], [x[key] or 0 for x in summaries],
                  color=[x["color"] for x in summaries], edgecolor="white")
    ax.bar_label(bars, padding=3, fmt="%.0f")
    ax.set_title(title)
    ax.set_ylabel(ylabel)
    ax.set_ylim(bottom=0)
    ax.grid(axis="y", alpha=0.25)
    return figure_image(fig)


def session_observations(trials, summaries):
    """Group descriptive totals and zero-response trial numbers by condition."""
    notes = []
    for summary in summaries:
        group = [t for t in trials if t["condition"] == summary["id"]]
        valid = [t for t in group if t["anticipatory_count"] is not None]
        # Post-odor means odor OFF to ITI, even in the single-condition report.
        post = [int(np.sum((t["lick_times_ms"] >= t["odor_off_ms"]) &
                           (t["lick_times_ms"] < t["analysis_end_ms"])))
                for t in group if t["odor_off_ms"] is not None]
        def trial_list(items):
            return ", ".join(str(t["number"]) for t in items) or "None"
        def total_text(values):
            if not values:
                return "N/A"
            return str(sum(values)) + (f" (available for {len(values)}/{len(group)} trials)" if len(values) != len(group) else "")
        bullets = [
            f"Total trials: {len(group)}",
            f"Total post-odor licks: {total_text(post)}",
            f"Total rewards: {summary['total_rewards']}",
            f"Total anticipatory licks: {total_text([t['anticipatory_count'] for t in valid])}",
            f"Trials without anticipatory licking: {trial_list([t for t in valid if t['anticipatory_count'] == 0]) if valid else 'N/A'}",
            f"Trials without rewards: {trial_list([t for t in group if t['reward_count'] == 0])}",
        ]
        if len(valid) != len(group):
            bullets.append(f"Anticipatory licking unavailable in trials: {trial_list([t for t in group if t['anticipatory_count'] is None])}")
        notes.append({"name": summary["name"], "color": summary["color"], "bullets": bullets})
    return notes


def delete_upload():
    path = session.pop("upload_path", None)
    if path and os.path.isfile(path):
        try:
            os.remove(path)
        except OSError:
            pass


@app.route("/upload", methods=["GET", "POST"])
def upload():
    if request.method == "POST":
        uploaded = request.files.get("file")
        if not uploaded or not uploaded.filename.lower().endswith(".mat"):
            flash("Please select a MATLAB (.mat) file.")
            return redirect(url_for("upload"))
        delete_upload()
        session.pop("demo", None)
        filename = secure_filename(uploaded.filename) or "session.mat"
        path = os.path.join(UPLOAD_FOLDER, f"{uuid.uuid4().hex}_{filename}")
        uploaded.save(path)
        try:
            metadata = inspect_file(path)
        except Exception as exc:
            if os.path.exists(path):
                os.remove(path)
            flash(f"Could not inspect this MATLAB file: {exc}")
            return redirect(url_for("upload"))
        session["upload_path"] = path
        session["filename"] = filename
        session["metadata"] = metadata
        return redirect(url_for("configure"))
    return render_template("index.html", page="upload", palette=PALETTE)


@app.route("/")
def home():
    return render_template("index.html", page="home")


@app.route("/about")
def about():
    return render_template("index.html", page="about")


@app.route("/guide")
def guide():
    return render_template("index.html", page="guide")


@app.route("/configure")
def configure():
    if not session.get("upload_path") or not os.path.isfile(session["upload_path"]):
        flash("Please upload a MATLAB file first.")
        return redirect(url_for("upload"))
    return render_template("index.html", page="configure", metadata=session["metadata"],
                           filename=session.get("filename"), palette=PALETTE,
                           plot_options=PLOT_OPTIONS, total_options=TOTAL_OPTIONS)


@app.route("/analyze", methods=["POST"])
def analyze():
    path = session.get("upload_path")
    if not path or not os.path.isfile(path):
        flash("The uploaded file is no longer available. Please upload it again.")
        return redirect(url_for("upload"))
    try:
        iti_text = request.form.get("iti_seconds", "").strip()
        pre_text = request.form.get("pre_odor_seconds", "").strip()
        if not iti_text or not pre_text:
            raise ValueError("Enter both the ITI and pre-odor display duration.")
        iti_seconds, pre_seconds = float(iti_text), float(pre_text)
        if not np.isfinite(iti_seconds) or iti_seconds <= 0:
            raise ValueError("ITI must be a positive number.")
        if not np.isfinite(pre_seconds) or pre_seconds <= 0 or pre_seconds > iti_seconds:
            raise ValueError("Pre-odor duration must be positive and cannot exceed the ITI.")

        metadata = session["metadata"]
        ids = metadata["condition_ids"]
        labels, colors = {}, {}
        for cid in ids:
            label = request.form.get(f"condition_name_{cid}", "").strip()
            color_key = request.form.get(f"condition_color_{cid}", "")
            if not label or color_key not in PALETTE:
                raise ValueError(f"Enter a name and choose a color for condition {cid}.")
            labels[cid] = label
            colors[cid] = PALETTE[color_key][1]

        selected_plots = set(request.form.getlist("plots")) & {x[0] for x in PLOT_OPTIONS}
        selected_totals = set(request.form.getlist("totals")) & {x[0] for x in TOTAL_OPTIONS}
        show_words = request.form.get("in_words") == "yes"
        if not selected_plots and not selected_totals and not show_words:
            raise ValueError("Select at least one figure or In words.")

        data = sio.loadmat(path, simplify_cells=True)
        names = trial_names_from(data)

        # Explicitly branch: one-condition files use the single-condition pipeline;
        # files with multiple condition IDs use the interleaved-condition pipeline.
        if len(ids) == 1:
            trials = analyze_single_condition(data, names, ids[0], iti_seconds)
        else:
            trials = analyze_interleaved_conditions(data, names, ids, iti_seconds)

        summaries = []
        for cid in ids:
            group = [t for t in trials if t["condition"] == cid]
            anticipatory = [t["anticipatory_count"] for t in group if t["anticipatory_count"] is not None]
            summaries.append({
                "id": cid, "name": labels[cid], "color": colors[cid], "trial_count": len(group),
                "total_licks": sum(t["lick_count"] for t in group),
                "total_rewards": sum(t["reward_count"] for t in group),
                "total_anticipatory": sum(anticipatory) if anticipatory else None,
                "anticipatory_valid": len(anticipatory),
            })

        generated = []
        for summary in summaries:
            group = [t for t in trials if t["condition"] == summary["id"]]
            cid, label, color = summary["id"], summary["name"], summary["color"]
            if "raster" in selected_plots:
                generated.append({"category": "raster", "title": f"{label} — Raster plot", "image": raster_plot(group, trials, color, label, pre_seconds)})
            if "licks" in selected_plots:
                generated.append({"category": "licks", "title": f"{label} — Licks per trial", "image": trial_plot(group, "lick_count", color, label, "Licks per trial", "Number of licks")})
            if "rewards" in selected_plots:
                generated.append({"category": "rewards", "title": f"{label} — Rewards per trial", "image": trial_plot(group, "reward_count", color, label, "Rewards per trial", "Number of rewards")})
            if "anticipatory" in selected_plots:
                generated.append({"category": "anticipatory", "title": f"{label} — Anticipatory licks per trial", "image": trial_plot(group, "anticipatory_count", color, label, "Anticipatory licks per trial", "Number of licks")})

        total_definitions = {
            "total_licks": ("Total licks by condition", "Total licks"),
            "total_rewards": ("Total rewards by condition", "Total rewards"),
            "total_anticipatory": ("Total anticipatory licks by condition", "Total anticipatory licks"),
        }
        for key in ("total_licks", "total_rewards", "total_anticipatory"):
            if key in selected_totals:
                title, ylabel = total_definitions[key]
                if key != "total_anticipatory" or any(s["total_anticipatory"] is not None for s in summaries):
                    generated.append({"category": "totals", "title": title, "image": total_plot(summaries, key, title, ylabel)})

        warnings = []
        if any(t["anticipatory_count"] is None for t in trials):
            warnings.append("Some trials have no valid odor-off event; anticipatory counts are omitted for those trials.")
        export_csv = csv_text(['file','condition','trial','licks (figure definition)','post-odor licks','rewards','anticipatory licks'], [[session.get('filename'), labels[t['condition']], t['number'], t['lick_count'], int(np.sum((t['lick_times_ms'] >= t['odor_off_ms']) & (t['lick_times_ms'] < t['analysis_end_ms']))) if t['odor_off_ms'] is not None else None, t['reward_count'], t['anticipatory_count']] for t in trials])
        report_notes = [f"{g['name']}: " + '; '.join(g['bullets']) for g in session_observations(trials,summaries)]
        return render_template("index.html", page="results", export_csv=export_csv, report_notes=report_notes, report_settings=f"{session.get('filename')} | ITI {iti_seconds}s | Pre-odor {pre_seconds}s", filename=session.get("filename"),
                               summaries=summaries, generated=generated, warnings=warnings,
                               observations=session_observations(trials, summaries) if show_words else [],
                               show_words=show_words,
                               iti_seconds=iti_seconds, pre_seconds=pre_seconds)
    except Exception as exc:
        flash(str(exc))
        return redirect(url_for("configure"))


@app.route("/choose")
def analysis_choice():
    return render_template("index.html", page="choice")


from longitudinal import register
cleanup_longitudinal = register(app, inspect_file, trial_names_from, analyze_single_condition,
                                analyze_interleaved_conditions, figure_image, PALETTE, UPLOAD_FOLDER)


@app.route('/demo', methods=['GET','POST'])
def demo():
    if request.method == 'GET':
        return render_template('index.html', page='demo')
    mode = request.form.get('mode')
    if mode not in ('single','two','long'):
        return redirect(url_for('demo'))
    delete_upload(); cleanup_longitudinal(); session.clear()
    session['demo'] = mode
    if mode == 'long':
        items=[]
        for day,label in enumerate(['baseline','day1','day2','day3','retest']):
            stored=uuid.uuid4().hex+'.mat'; path=os.path.join(UPLOAD_FOLDER,stored)
            demo_file(path,2,day)
            items.append(dict(name='demo_'+label+'.mat',stored=stored,meta=inspect_file(path),label=label))
        session['long_files']=items
        return redirect(url_for('multiple_configure'))
    path=os.path.join(UPLOAD_FOLDER,uuid.uuid4().hex+'.mat')
    demo_file(path,1 if mode=='single' else 2)
    session['upload_path']=path; session['filename']='demo_'+mode+'.mat'; session['metadata']=inspect_file(path)
    return redirect(url_for('configure'))

@app.route("/reset")
def reset():
    delete_upload()
    cleanup_longitudinal()
    session.clear()
    return redirect(url_for("home"))


if __name__ == "__main__":
    app.run(debug=True)
