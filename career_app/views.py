from django.shortcuts import render
import pandas as pd
import joblib

# Load your trained model
model = joblib.load('ml_model/career_recommender_model.pkl')

def index(request):
    return render(request, 'index.html')

def service(request):
    if request.method == 'POST':
        age = request.POST.get('age')
        education = request.POST.get('education')
        skills = request.POST.get('skills')
        interests = request.POST.get('interests')

        # Combine skills and interests into a single text field
        profile_text = f"{skills}, {interests}"

        # ✅ Match the exact column names used in training
        input_data = pd.DataFrame([[age, education, profile_text]],
                                  columns=['Age', 'Education', 'ProfileText'])

        # ✅ Predict top 3 probable careers
        probabilities = model.predict_proba(input_data)[0]
        classes = model.classes_

        # Combine and sort
        result = sorted(zip(classes, probabilities * 100), key=lambda x: x[1], reverse=True)
        top_results = result[:3]  # top 3 results

        return render(request, 'results.html', {'results': top_results})

    return render(request, 'service.html')
