LICK BEHAVIOR ANALYSIS
======================

ABOUT
-----
A local Flask web application for analyzing odor-cued behavioral MATLAB
recordings. It supports single-condition sessions and interleaved-condition
sessions, and can generate lick rasters, licks per trial, rewards per trial,
anticipatory licks per trial, and condition-total comparison graphs.

PROJECT FILES
-------------
app.py                 Flask routes and the two analysis pipelines.
templates/index.html   Website pages, navigation, styling, and theme toggle.
test_app.py            Automated tests for the scientific analysis functions.

The templates folder must remain named exactly "templates".

REQUIRED LIBRARIES
------------------
Install with:
    py -m pip install flask scipy numpy matplotlib

Werkzeug is installed automatically with Flask. Other modules used by the
application (os, re, io, base64, uuid) are part of Python's standard library.

DATA FILES
----------
The application accepts MATLAB .mat files with trial variables named
Trial1, Trial2, Trial3, etc.

Each trial must contain:
- AnalogData.SampleInterval: milliseconds per sample.
- AnalogData.Button.Btn1: licking signal.
- BehavioralCodes.CodeNumbers: behavioral event codes.
- BehavioralCodes.CodeTimes: event timestamps in milliseconds.

Event codes currently expected:
- 23: odor onset
- 24: odor offset
- 27: reward delivery
- 18: trial end

Single-condition files may omit the Condition field; all trials are then
assigned to one condition. Interleaved files must contain a numeric Condition
field in every trial. Trials are grouped by this field.

TIMING SETTINGS
---------------
The user enters the ITI duration and pre-odor display duration for each
analysis. The ITI is the final portion of the recorded trial excluded from
that trial's post-odor behavioral period. The pre-odor display uses the
selected final seconds of the immediately preceding trial's ITI.

RUN THE WEBSITE
---------------
From the project folder, run:
    py app.py

Then open:
    http://127.0.0.1:5000

The homepage links to Analyze, About, and Data Guide. The light/dark theme
choice is saved in the browser and persists while navigating the site.

RUN TESTS
---------
    py -m unittest test_app.py

The tests use artificial data to test the two analysis pipelines. They do not
replace validation against real experimental files and the reference MATLAB
scripts.

Dashboard update: sidebar, persistent theme, static/logo.png and favicon.png, figure tabs and session insights. Keep the static folder alongside templates.

LONGITUDINAL ANALYSIS
Choose Analyze > Multiple sessions. Upload at least two distinct recordings
from the same animal. Set ITI for each file, confirm session labels and
condition mapping. Separate blocks can share a label if conditions differ.
Baseline labels sort first, retest last, other labels in natural order.
Graphs use post-odor licks (odor OFF to ITI), rewards (code 27), and
anticipatory licks (odor ON to OFF). Graphs use session totals, not per-trial averages. Across-session means
weight each available session equally. Missing or incomplete totals are N/A.
Pre-odor display is not needed. Single-session analysis is unchanged.
longitudinal.py is required alongside app.py. No extra dependencies.

UX update: Demo generates deterministic synthetic MAT files on demand. The report is a standalone HTML file (open in a browser and print to PDF if desired). CSV and ZIP exports run locally in the browser. Session order is editable; configuration is remembered in browser session storage for the current upload. No new dependencies.
