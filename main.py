import subprocess

print("Starting Predictive Maintenance System")

print("Training Model...")
subprocess.run(["python", "src/train.py"])

print("Running Predictions...")
subprocess.run(["python", "src/predict.py"])

print("Process Completed")