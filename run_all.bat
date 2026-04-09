@echo off
REM Ensure we run from project root (the folder containing this script)
cd /d %~dp0
echo Running from %cd%

REM Ensure Python finds project packages
set PYTHONPATH=%cd%;%PYTHONPATH%
echo PYTHONPATH set to %PYTHONPATH%

REM Run quick pipeline: EDA -> train tabular -> train image-only -> train multimodal -> evaluate
python scripts/eda_partie0.py --data patients_cancer_poumon.csv --out outputs/partie0_report.txt
IF %ERRORLEVEL% NEQ 0 (
	echo EDA failed, aborting.
	pause
	exit /b %ERRORLEVEL%
)

python scripts/train_partie1.py --data patients_cancer_poumon.csv --target risque_malignite --out models/partie1_rf.pkl --quick
IF %ERRORLEVEL% NEQ 0 (
	echo Train partie1 failed, aborting.
	pause
	exit /b %ERRORLEVEL%
)

python scripts/train_partie2_image_only.py --data patients_cancer_poumon.csv --images_dir jsrt_subset --out models/partie2_image_rf.pkl --quick
IF %ERRORLEVEL% NEQ 0 (
	echo Train image-only failed, aborting.
	pause
	exit /b %ERRORLEVEL%
)

python scripts/train_partie2_multimodal.py --data patients_cancer_poumon.csv --images_dir jsrt_subset --model1 models/partie1_rf.pkl --out models/partie2_multimodal.pkl --quick
IF %ERRORLEVEL% NEQ 0 (
	echo Train multimodal failed, aborting.
	pause
	exit /b %ERRORLEVEL%
)

python scripts/evaluate_partie1.py --model models/partie1_rf.pkl --test outputs/partie1_test.csv
IF %ERRORLEVEL% NEQ 0 (
	echo Evaluation failed.
)

echo Done.
