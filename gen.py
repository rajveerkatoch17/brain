import os
import pandas as pd
import pydicom

# Mapping of class index to name
class_map = {
    0: "No hemorrhage",
    1: "Epidural",
    2: "Intraparenchymal",
    3: "Intraventricular",
    4: "Subarachnoid",
    5: "Subdural"
}

def dicom_dataset_to_csv(dataset_dir, output_csv):
    records = []
    for class_id, class_name in class_map.items():
        class_dir = os.path.join(dataset_dir, str(class_id))
        if not os.path.isdir(class_dir):
            continue

        for f in os.listdir(class_dir):
            if f.lower().endswith(".dcm"):
                path = os.path.join(class_dir, f)
                try:
                    dcm = pydicom.dcmread(path, stop_before_pixels=True)

                    record = {
                        "file_path": path,
                        "label": class_id,
                        "label_name": class_name,
                        "PatientID": getattr(dcm, "PatientID", None),
                        "PatientAge": getattr(dcm, "PatientAge", None),
                        "PatientSex": getattr(dcm, "PatientSex", None),
                        "Modality": getattr(dcm, "Modality", None),
                        "StudyDate": getattr(dcm, "StudyDate", None),
                    }
                    records.append(record)
                except Exception as e:
                    print(f"Skipping {path}: {e}")

    df = pd.DataFrame(records)
    df.to_csv(output_csv, index=False)
    print(f"✅ CSV saved at {output_csv} with {len(df)} records")

# Example usage
dicom_dataset_to_csv(r"F:\brain\dataset", r"F:\brain\dataset\dataset_labels.csv")
