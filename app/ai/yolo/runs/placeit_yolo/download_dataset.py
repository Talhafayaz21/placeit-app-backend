from roboflow import Roboflow

rf = Roboflow(api_key="llX2WNPwD8YATLdJKAOX")

workspace = rf.workspace("YOUR_WORKSPACE")

project = workspace.project("YOUR_PROJECT")

dataset = project.version(1).download("yolov8")

print("Dataset downloaded successfully!")