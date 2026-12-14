# BookEra

BookEra is the app for predicting whether a passage or a book belongs to romanticism, realism, naturalism or modernism. 

The app is a small chat page where user pastes a passage or attach a whole book as a .txt file, pick a model
(Naive Bayes, TF-IDF, BERT, or Compare all), and the app shows the predicted movement with the confidence score of each style.

<img width="3824" height="2120" alt="image" src="https://github.com/user-attachments/assets/4247ccf2-efde-46ab-8cfc-390610642955" />


## Usage 

### 1. Save the models in the notebook & Download the folder
The notebook has a cell that saves Naive Bayes and TF-IDF + logistic regression into the BERT folder `bookera_data/bert_best`. If you don't want to run the notebook, you can find the bert_best [here](https://drive.google.com/drive/folders/11ed5uZXDTyofnoUZ0wLT-KbVID0W2Xrr?usp=sharing). 

The file is about 430 MB. With `USE_DRIVE = True` you can also download the folder from Google Drive.

In the end make sure that you put the files in bookera_app, so that it's path is `project/bookera_app/bert_best`.

## 2. Install and run
You need Python 3.10 or newer. In a terminal, in the `bookera_app` folder run the following command:
```
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

The app should open automatically or you can visit [http://localhost:8501/](http://localhost:8501/).

