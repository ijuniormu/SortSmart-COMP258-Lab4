# SortSmart Project Specification

## 1. Purpose
SortSmart is a web application that classifies a photo of a household item into a waste-material category. It then provides clearly labelled, general AI-generated guidance about preparing or disposing of the item.

## 2. User Input
- The user uploads exactly one image file.
- Accepted formats: JPG, JPEG, and PNG.
- The backend rejects missing, invalid, corrupted, or unsupported files.
- The interface shows an image preview before classification.

## 3. Neural-Network Output
The TensorFlow/Keras image-classification model returns:
- one predicted class: `cardboard`, `glass`, `metal`, `paper`, `plastic`, or `trash`;
- a confidence score from 0 to 100%;
- probability scores for all six classes.

## 4. GenAI Output
The application sends only the neural-network predicted class and confidence score to the Generative AI service.

The interface displays the response under the label:
**AI-generated general guidance**

The generated response must provide 2–3 short, general preparation or disposal suggestions. It must not be presented as the neural-network prediction.

## 5. Safety and Responsible Use
- The application must state that local municipal disposal rules may differ.
- The application must not claim to identify hazardous waste, medical waste, batteries, chemicals, or electronic waste.
- A low-confidence prediction must display an uncertainty warning.
- Users should check local municipal guidance before disposal.
- The model may make incorrect predictions, especially for dirty, mixed, damaged, unusual, or poorly lit items.

## 6. Functional Requirements
1. The user can upload a JPG, JPEG, or PNG image.
2. The backend validates the uploaded file.
3. The saved TensorFlow/Keras model is loaded once when the backend starts.
4. The backend returns model results through `POST /predict` in JSON format.
5. The UI displays a loading state while a prediction is being created.
6. The UI displays the predicted class and confidence score.
7. The UI displays a clear error message for invalid uploads or unavailable services.
8. The UI displays the GenAI guidance separately from the model prediction.
9. The backend provides `GET /health` to confirm that the service and model are available.

## 7. API Result Format
A successful `POST /predict` response must follow this structure:

```json
{
  "predicted_class": "plastic",
  "confidence": 94.2,
  "probabilities": {
    "cardboard": 0.01,
    "glass": 0.01,
    "metal": 0.01,
    "paper": 0.01,
    "plastic": 0.942,
    "trash": 0.026
  }
}
```

## 8. Success Criteria and Tests

The project is complete when all of the following are demonstrated:

- The trained model is saved to disk as models/sortsmart.keras.
- The backend reloads the saved model without retraining it.
- GET /health reports that the backend is running and the model is loaded.
- POST /predict returns valid JSON matching the documented structure for a valid test image.
- Invalid uploads are rejected safely with a clear error response.
- The interface displays loading, success, empty, and error states.
- The GenAI feature is clearly labelled and handles a missing API key or API failure safely.
- Automated tests for model reload, upload validation, and API response format pass.

## 9. Out of Scope

- Identifying hazardous waste, batteries, chemicals, medical waste, or electronics.
- Guaranteeing local recycling eligibility.
- Replacing official municipal disposal guidance.
- Native mobile application development.