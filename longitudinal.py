"""Multiple-session analysis; independent of the single-session routes."""
import os
import re
import uuid
import hashlib
import numpy as np
import scipy.io as sio
from matplotlib.figure import Figure
from flask import request, render_template, redirect, url_for, session, flash
from werkzeug.utils import secure_filename
from extras import csv_text

METRICS = [('licks', 'Post-odor licks'), ('rewards', 'Rewards'),
           ('anticipatory', 'Anticipatory licks')]
OPTIONS = [(f'{kind}_{key}', f'{label}: {description}')
           for kind, description in [('trend', 'across sessions'), ('mean', 'average across sessions')]
           for key, label in METRICS]


def natural_key(name):
    return [int(x) if x.isdigit() else x.lower() for x in re.split(r'(\d+)', name)]


def session_label(filename):
    match = re.search(r'(?:^|_)(baseline\d*|day\d+|retest\d*)(?:_|\.|$)', filename, re.I)
    return match.group(1).lower() if match else os.path.splitext(filename)[0]


def aggregate(records, condition_ids):
    """Pool disjoint condition blocks with the same session label; never treat missing as zero."""
    days = {}
    for label, groups in records:
        day = days.setdefault(label, {})
        for cid, rows in groups.items():
            if cid in day:
                raise ValueError(f'{label}: more than one file supplies condition {cid}. Use distinct session labels.')
            day[cid] = rows
    result = {}
    for label, groups in days.items():
        result[label] = {}
        for cid in condition_ids:
            rows = groups.get(cid, [])
            values = {}
            for key, _ in METRICS:
                valid = [r[key] for r in rows if r[key] is not None]
                values[key] = dict(total=sum(valid) if valid and len(valid) == len(rows) else None,
                                   
                                   valid=len(valid))
            result[label][cid] = dict(trials=len(rows), metrics=values)
    def order(label):
        lower = label.lower()
        return (0 if lower.startswith('baseline') else 2 if lower.startswith('retest') else 1, natural_key(label))
    return result


def session_totals(results, cid, key):
    return [day[cid]['metrics'][key]['total'] for day in results.values()
            if day[cid]['metrics'][key]['total'] is not None]


def register(app, inspect_file, trial_names_from, single, interleaved, figure_image, palette, upload_folder):
    def cleanup():
        for item in session.pop('long_files', []):
            path = os.path.join(upload_folder, item['stored'])
            if os.path.isfile(path):
                os.remove(path)

    @app.route('/multiple', methods=['GET', 'POST'])
    def multiple():
        if request.method == 'POST':
            cleanup()
            session.pop("demo", None)
            items = []
            try:
                files = request.files.getlist('files')
                if len(files) < 2:
                    raise ValueError('Choose at least two MATLAB files.')
                hashes = set()
                for file in files:
                    if not file.filename.lower().endswith('.mat'):
                        raise ValueError('Only .mat files are supported.')
                    raw = file.read()
                    digest = hashlib.sha256(raw).hexdigest()
                    if digest in hashes:
                        raise ValueError('Duplicate file contents detected. Upload each recording only once.')
                    hashes.add(digest)
                    name = secure_filename(file.filename) or 'session.mat'
                    stored = uuid.uuid4().hex + '.mat'
                    path = os.path.join(upload_folder, stored)
                    item = dict(name=name, stored=stored)
                    items.append(item)
                    with open(path, 'wb') as f:
                        f.write(raw)
                    item['meta'] = inspect_file(path)
                    item['label'] = session_label(name)
                items.sort(key=lambda x: natural_key(x['name']))
                session['long_files'] = items
                return redirect(url_for('multiple_configure'))
            except Exception as exc:
                session['long_files'] = items
                cleanup()
                flash(str(exc))
        return render_template('index.html', page='multiple_upload')

    @app.route('/multiple/configure')
    def multiple_configure():
        items = session.get('long_files', [])
        if not items:
            return redirect(url_for('multiple'))
        ids = sorted({cid for item in items for cid in item['meta']['condition_ids']})
        return render_template('index.html', page='multiple_configure', files=items, ids=ids,
                               palette=palette, options=OPTIONS)

    @app.route('/multiple/results', methods=['POST'])
    def multiple_results():
        items = session.get('long_files', [])
        if not items:
            return redirect(url_for('multiple'))
        try:
            ids = sorted({cid for item in items for cid in item['meta']['condition_ids']})
            if not ids or len(ids)>8:
                raise ValueError('Choose valid condition IDs.')
            labels = {cid: request.form[f'name_{cid}'].strip() for cid in ids}
            colors = {cid: palette[request.form[f'color_{cid}']][1] for cid in ids}
            if not all(labels.values()) or len(set(labels.values())) != len(ids):
                raise ValueError('Condition names must be nonempty and distinct.')
            selected = set(request.form.getlist('graphs')) & dict(OPTIONS).keys()
            words = request.form.get('in_words') == 'yes'
            if not selected and not words:
                raise ValueError('Select at least one output.')
            records = []
            order_indices = sorted(range(len(items)), key=lambda i: int(request.form.get(f"order_{i}", i+1)))
            for i in order_indices:
                item = items[i]
                iti = float(request.form[f'iti_{i}'])
                label = request.form[f'label_{i}'].strip()
                if not label or not np.isfinite(iti) or iti <= 0:
                    raise ValueError('Each file needs a session label and positive ITI.')
                data = sio.loadmat(os.path.join(upload_folder, item['stored']), simplify_cells=True)
                names = trial_names_from(data)
                detected = item['meta']['condition_ids']
                try:
                    if len(detected) == 1:
                        target = detected[0] if len(ids) == 1 else int(request.form[f"map_{i}"])
                        trials = single(data, names, target, iti)
                    else:
                        trials = interleaved(data, names, detected, iti)
                except Exception as exc:
                    raise ValueError(f"{item['name']}: {exc}") from exc
                groups = {}
                for t in trials:
                    off, end = t['odor_off_ms'], t['analysis_end_ms']
                    if off is None or off > end:
                        post = anticipatory = None
                    else:
                        post = int(np.count_nonzero((t['lick_times_ms'] >= off) & (t['lick_times_ms'] < end)))
                        anticipatory = t['anticipatory_count']
                    groups.setdefault(t['condition'], []).append(dict(licks=post, rewards=t['reward_count'], anticipatory=anticipatory))
                records.append((label, groups))
            results = aggregate(records, ids)
            if len(results) < 2:
                raise ValueError('Use at least two distinct session labels for longitudinal analysis.')
            generated = []
            for option, title in OPTIONS:
                if option not in selected:
                    continue
                kind, key = option.split('_', 1)
                fig = Figure(figsize=(max(7, min(15, len(results)*1.1)), 4.5))
                ax = fig.subplots()
                if kind == 'trend':
                    for cid in ids:
                        values = [day[cid]['metrics'][key]['total'] for day in results.values()]
                        ax.plot(range(len(values)), [np.nan if v is None else v for v in values], '-o', color=colors[cid], label=labels[cid])
                    ax.set_xticks(range(len(results)), list(results), rotation=35, ha='right')
                    ax.set_xlabel('Session')
                    ax.legend()
                else:
                    for i, cid in enumerate(ids):
                        vals = session_totals(results, cid, key)
                        if vals:
                            ax.bar(i, np.mean(vals), color=colors[cid], width=.6)
                            ax.scatter(np.full(len(vals), i), vals, color='black', s=14, zorder=3)
                        else:
                            ax.text(i, 0, 'N/A', ha='center')
                    ax.set_xticks(range(len(ids)), [labels[c] for c in ids])
                ax.set_ylabel(dict(METRICS)[key] + (' per session' if kind == 'trend' else ' (mean session total)'))
                ax.set_title(title)
                ax.set_ylim(bottom=0)
                ax.grid(axis='y', alpha=.2)
                generated.append(dict(category=kind, title=title, image=figure_image(fig)))
            export_csv=csv_text(['session','condition','trials','post-odor licks','rewards','anticipatory licks'], [[label,labels[cid],day[cid]['trials'],*[day[cid]['metrics'][key]['total'] for key,_ in METRICS]] for label,day in results.items() for cid in ids])
            report_notes=[labels[cid]+': '+'; '.join(f"Average {title.lower()} per session: {np.mean(vals):.2f}" if (vals:=session_totals(results,cid,key)) else f"{title}: N/A" for key,title in METRICS) for cid in ids]
            report_settings='; '.join(f"{request.form[f'label_{i}']} ({items[i]['name']}): ITI {request.form[f'iti_{i}']} s" for i in order_indices)
            return render_template('index.html', page='multiple_results', generated=generated, export_csv=export_csv, report_notes=report_notes, report_settings=report_settings,
                                   results=results, ids=ids, labels=labels, colors=colors,
                                   metrics=METRICS, show_words=words,
                                   averages={cid:{key:session_totals(results,cid,key) for key,_ in METRICS} for cid in ids}, np=np)
        except Exception as exc:
            flash(str(exc))
            return redirect(url_for('multiple_configure'))

    @app.route('/multiple/reset')
    def multiple_reset():
        cleanup()
        return redirect(url_for('analysis_choice'))
    return cleanup
