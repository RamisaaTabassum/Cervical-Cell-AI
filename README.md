# Cervical Cell AI — MobileNetV3Small Main Supervised Deployment

This deployment package uses **MobileNetV3Small + CBAM** as the Main Supervised Model.

## Main model
- Model file: `models/FINAL_MobileNetV3Small_CBAM.keras`
- Backup checkpoint: `models/best.weights.h5`
- Input: RGB, 300 × 300, float32 pixel values in the 0–255 range
- The model contains its own MobileNetV3 preprocessing layer.
- Output: 5-class softmax
- Parameters: 1,206,367

The supplied `best.weights.h5` and the weights embedded in the `.keras` archive were compared dataset-by-dataset; all 249 weight/optimizer datasets match exactly.

## Notebook-reported results
- Hyperparameter search: 45/45 configurations completed
- Selected configuration: Adam, learning rate 0.001, batch size 32
- Best tuning validation accuracy: 96.1983%
- Final independent test accuracy: 94.0496% (569/605)
- Macro precision: 93.9900%
- Macro recall: 94.0398%
- Macro F1: 93.9813%
- Macro ROC-AUC: 99.4661%

The 96.1983% result is the best validation accuracy from hyperparameter tuning. It is **not** the final test accuracy. The final independent test accuracy is 94.0496%.

## Class order
1. Parabasal
2. Dyskeratotic
3. Metaplastic
4. Superficial-Intermediate
5. Koilocytotic

## Run locally
```bash
pip install -r requirements.txt
streamlit run app.py
```

The package includes the confusion matrices and five Notebook-generated Grad-CAM examples under `results/`.

## Deployment note
Only the MobileNetV3Small + CBAM checkpoint is included as an executable model in this package. The previous website ZIP contained Git LFS pointer placeholders for the teacher and MobileNetV3Large checkpoints; those unavailable pointer files are not presented as runnable models here.

## Research-use disclaimer
This application is for academic research and demonstration only. It is not a medical diagnostic device and must not be used to make clinical decisions.
