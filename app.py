import pandas as pd
from sklearn.preprocessing import LabelEncoder
import numpy as np
# data= pd.read_csv("D:\\vs\VScode\projects\Carrier-Path-Advisory-System\Carrier-Path-Advisory-System\stud.csv")
data = pd.read_csv("D:/vs/VScode/projects/Carrier-Path-Advisory-System/Carrier-Path-Advisory-System/stud.csv")
pd.set_option('display.max_columns',None) 
pd.set_option('display.max_rows',None)
data.head(6)
data.info()
data.isnull().sum()
label_encoder = LabelEncoder()

# Assuming 'data' is your DataFrame and 'Courses' is a column in it
data['Courses_label'] = label_encoder.fit_transform(data['Courses'])


data['Courses_label'].value_counts()
y=data['Courses_label']
categorical_columns = ['Drawing','Dancing','Singing','Sports','Video Game','Acting','Travelling','Gardening','Animals','Photography','Teaching','Exercise','Coding','Electricity Components','Mechanic Parts','Computer Parts','Researching','Architecture','Historic Collection','Botany','Zoology','Physics','Accounting','Economics','Sociology','Geography','Psycology','History','Science','Bussiness Education','Chemistry','Mathematics','Biology','Makeup','Designing','Content writing','Crafting','Literature','Reading','Cartooning','Debating','Asrtology','Hindi','French','English','Urdu','Other Language','Solving Puzzles','Gymnastics','Yoga','Engineering','Doctor','Pharmisist','Cycling','Knitting','Director','Journalism','Bussiness','Listening Music']  # Replace with your categorical columns


label_encoders = {}

for col in categorical_columns:
    label_encoder = LabelEncoder()
    data[col] = label_encoder.fit_transform(data[col])
    label_encoders[col] = label_encoder

data.head()
dataab=data.drop(['Courses'],axis=1)# drop course column after encoding
dataab.head()
X=['Drawing','Dancing','Singing','Sports','Video Game','Acting','Travelling','Gardening','Animals','Photography','Teaching','Exercise','Coding','Electricity Components','Mechanic Parts','Computer Parts','Researching','Architecture','Historic Collection','Botany','Zoology','Physics','Accounting','Economics','Sociology','Geography','Psycology','History','Science','Bussiness Education','Chemistry','Mathematics','Biology','Makeup','Designing','Content writing','Crafting','Literature','Reading','Cartooning','Debating','Asrtology','Hindi','French','English','Urdu','Other Language','Solving Puzzles','Gymnastics','Yoga','Engineering','Doctor','Pharmisist','Cycling','Knitting','Director','Journalism','Bussiness','Listening Music']

# Create a new DataFrame 'X_df' by selecting columns from the 'dataab' DataFrame based on the 'X' list.
X_df = dataab[X]

# Create the target variable 'Y' by extracting the 'Courses_label' column from the 'dataab' DataFrame.
Y = dataab['Courses_label']
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report

# Split the data into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(X_df, Y, test_size=0.2, random_state=42)

model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

# Make predictions on the test set
y_pred = model.predict(X_test)

# Evaluate the model
accuracy = accuracy_score(y_test, y_pred)
print(f"Accuracy: {accuracy:.2f}")
# Generate a classification report
# Generate a classification report to provide more detailed evaluation metrics
classification_rep = classification_report(y_test, y_pred)
print("Classification Report:\n", classification_rep)
import joblib

# Assuming you have a trained model object named 'model'
# Save the model to a file
joblib.dump(model , 'model .pkl')
import joblib

# Load the model from the saved file
loaded_model = joblib.load('model .pkl')
user_input = {}
feature_names=['Drawing','Dancing','Singing','Sports','Video Game','Acting','Travelling','Gardening','Animals','Photography','Teaching','Exercise','Coding','Electricity Components','Mechanic Parts','Computer Parts','Researching','Architecture','Historic Collection','Botany','Zoology','Physics','Accounting','Economics','Sociology','Geography','Psycology','History','Science','Bussiness Education','Chemistry','Mathematics','Biology','Makeup','Designing','Content writing','Crafting','Literature','Reading','Cartooning','Debating','Asrtology','Hindi','French','English','Urdu','Other Language','Solving Puzzles','Gymnastics','Yoga','Engineering','Doctor','Pharmisist','Cycling','Knitting','Director','Journalism','Bussiness','Listening Music']

# Collect user input for each feature
for feature in feature_names:
    user_value = float(input(f"Enter value for {feature} (0 or 1): "))
    user_input[feature] = user_value

# Create a DataFrame from user input
user_data = pd.DataFrame([user_input])

# Ensure that the user input DataFrame has the same columns as your training data
# Add missing columns with zeros
missing_columns = set(X_train.columns) - set(user_data.columns)
for column in missing_columns:
    user_data[column] = 0  # Add missing columns and set them to 0

# Make a prediction using the model
prediction = model.predict(user_data)

# Define a mapping from numeric values to categories
numeric_to_category = {
    0: 'Animation, Graphics and Multimedia',
    1: 'B.Arch- Bachelor of Architecture',
    2: 'B.Com- Bachelor of Commerce',
    3: 'B.Ed.',
    4: 'B.Sc- Applied Geology',
    5: 'B.Sc- Nursing',
    6: 'B.Sc. Chemistry',
    7: 'B.Sc. Mathematics',
    8: 'B.Sc.- Information Technology',
    9: 'B.Sc.- Physics',
    10: 'B.Tech.-Civil Engineering',
    11: 'B.Tech.-Computer Science and Engineering',
    12: 'B.Tech.-Electrical and Electronics Engineering',
    13: 'B.Tech.-Electronics and Communication Engineering',
    14: 'B.Tech.-Mechanical Engineering',
    15: 'BA in Economics',
    16: 'BA in English',
    17: 'BA in Hindi',
    18: 'BA in History',
    19: 'BBA- Bachelor of Business Administration',
    20: 'BBS- Bachelor of Business Studies',
    21: 'BCA- Bachelor of Computer Applications',
    22: 'BDS- Bachelor of Dental Surgery',
    23: 'BEM- Bachelor of Event Management',
    24: 'BFD- Bachelor of Fashion Designing',
    25: 'BJMC- Bachelor of Journalism and Mass Communication',
    26: 'BPharma- Bachelor of Pharmacy',
    27: 'BTTM- Bachelor of Travel and Tourism Management',
    28: 'BVA- Bachelor of Visual Arts',
    29: 'CA- Chartered Accountancy',
    30: 'CS- Company Secretary',
    31: 'Civil Services',
    32: 'Diploma in Dramatic Arts',
    33: 'Integrated Law Course- BA + LL.B',
    34: 'MBBS'
   }

# Make a prediction using the model
prediction = model.predict(user_data)

# Extract the numeric prediction (assuming prediction is a NumPy array)
numeric_prediction = prediction[0]

# Convert the numeric prediction to a categorical label
if numeric_prediction in numeric_to_category:
    categorical_prediction = numeric_to_category[numeric_prediction]


# Print the categorical prediction
print("i sugest you to go with ", categorical_prediction)

import tkinter as tk
from tkinter import ttk, messagebox
import matplotlib.pyplot as plt

# Define questions for the Holland Personality Test (RIASEC model)
holland_questions = {
    "R": [
        "I enjoy working with machines and tools.",
        "I like to work with numbers and solve mathematical problems.",
        "I prefer practical tasks over abstract ones."
    ],
    "I": [
        "I enjoy solving puzzles and brain teasers.",
        "I like conducting experiments and exploring new ideas.",
        "I enjoy analyzing data to find patterns and trends."
    ],
    "A": [
        "I enjoy drawing, painting, or creating visual art.",
        "I like expressing myself through music or dance.",
        "I like writing poetry or stories."
    ],
    "S": [
        "I enjoy helping people solve their problems.",
        "I like volunteering and contributing to my community.",
        "I enjoy teaching and educating others."
    ],
    "E": [
        "I enjoy taking on leadership roles and responsibilities.",
        "I like persuading and convincing others.",
        "I like organizing events and gatherings."
    ],
    "C": [
        "I prefer working with numbers and data.",
        "I like creating and following organized systems.",
        "I enjoy record-keeping and data analysis."
    ]
}

# Define information and career recommendations for each Holland Personality Type
personality_info = {
    "R": {
        "name": "Realistic",
        "description": "Realistic individuals are practical, hands-on, and enjoy working with tools and machines.",
        "careers": [
            "Carpenter",
            "Electrician",
            "Mechanic",
            "Plumber",
            "Welder"
        ]
    },
    "I": {
        "name": "Investigative",
        "description": "Investigative individuals are analytical and enjoy solving complex problems.",
        "careers": [
            "Scientist",
            "Engineer",
            "Researcher",
            "Computer Programmer",
            "Mathematician"
        ]
    },
    "A": {
        "name": "Artistic",
        "description": "Artistic individuals are creative and enjoy expressing themselves through art and design.",
        "careers": [
            "Artist",
            "Graphic Designer",
            "Writer",
            "Interior Designer",
            "Photographer"
        ]
    },
    "S": {
        "name": "Social",
        "description": "Social individuals are compassionate and enjoy helping and caring for others.",
        "careers": [
            "Teacher",
            "Social Worker",
            "Nurse",
            "Counselor",
            "Psychologist"
        ]
    },
    "E": {
        "name": "Enterprising",
        "description": "Enterprising individuals are ambitious and enjoy leadership roles and entrepreneurship.",
        "careers": [
            "Entrepreneur",
            "Sales Manager",
            "Marketing Manager",
            "Business Consultant",
            "Politician"
        ]
    },
    "C": {
        "name": "Conventional",
        "description": "Conventional individuals are detail-oriented and enjoy organizing and managing tasks and data.",
        "careers": [
            "Accountant",
            "Financial Analyst",
            "Data Analyst",
            "Office Manager",
            "Banker"
        ]
    }
}

# Function to create a window for the Holland Personality Test for a specific personality type
def create_personality_test_window(personality_type, questions, cumulative_scores):
    personality_window = tk.Toplevel()
    personality_window.title(f"Holland Personality Test - {personality_info[personality_type]['name']} Type")

    selected_choices = {}  # Store selected answers for each question

    def submit_test():
        # Calculate the Holland Codes based on the user's answers
        codes = {personality_type: 0}
        for question in questions:
            selected_index = choice_var_dict[questions.index(question)].get()
            codes[personality_type] += selected_index

        cumulative_scores[personality_type] = codes[personality_type]

        # Close the personality window
        personality_window.destroy()

    test_frame = ttk.Frame(personality_window)
    test_frame.pack()

    choice_var_dict = {}  # Store choice variables for each question

    for i, question in enumerate(questions):
        question_label = ttk.Label(test_frame, text=question)
        question_label.pack()

        choice_var = tk.IntVar()
        choice_var_dict[questions.index(question)] = choice_var

        choices = ["Strongly Disagree", "Disagree", "Neutral", "Agree", "Strongly Agree"]
        for j, choice in enumerate(choices):
            choice_radio = ttk.Radiobutton(test_frame, text=choice, variable=choice_var, value=j)
            choice_radio.pack()

    # Submit button
    submit_button = ttk.Button(test_frame, text="Submit Test", command=submit_test)
    submit_button.pack()

# Create a main window to display the results
main_window = tk.Tk()
main_window.title("Holland Personality Test")

# Create a dictionary to store cumulative scores for each personality type
cumulative_scores = {}

# Create windows for each personality type
for personality_type, questions in holland_questions.items():
    create_personality_test_window(personality_type, questions, cumulative_scores)

# Function to calculate and show the donut chart
def show_donut_chart(cumulative_scores):
    labels = [personality_info[ptype]['name'] for ptype in cumulative_scores.keys()]
    scores = list(cumulative_scores.values())

    # Calculate percentages
    total_score = sum(scores)
    percentages = [(score / total_score) * 100 for score in scores]

    # Create a donut chart
    fig, ax = plt.subplots()
    ax.pie(percentages, labels=labels, autopct='%1.1f%%', startangle=90, pctdistance=0.85)
    center_circle = plt.Circle((0, 0), 0.70, fc='white')
    fig.gca().add_artist(center_circle)

    ax.axis('equal')  # Equal aspect ratio ensures that pie is drawn as a circle.

    # Set the title
    plt.title("Aptitude Based Personality Type Distribution")

    # Show the donut chart
    plt.show()

# Function to calculate and show results
def calculate_and_show_results():
    # Calculate the dominant personality type based on cumulative scores
    dominant_personality = max(cumulative_scores, key=cumulative_scores.get)

    # Create a string to display the personality type and description
    personality_info_text = f"Your Holland Personality Type is: {personality_info[dominant_personality]['name']}\n"
    personality_info_text += f"Description: {personality_info[dominant_personality]['description']}\n\n"

    # Display career recommendations for the dominant personality
    personality_info_text += "Recommended Careers:\n"
    personality_info_text += "\n".join(personality_info[dominant_personality]['careers'])

    # Show the personality type and career recommendations
    messagebox.showinfo("Holland Personality Test Results", personality_info_text)

    # Calculate and show the donut chart
    show_donut_chart(cumulative_scores)

# Function to handle closing of the main window
def on_closing():
    main_window.destroy()

# Create a button to calculate and show results
calculate_button = ttk.Button(main_window, text="Calculate Results", command=calculate_and_show_results)
calculate_button.pack()

# Create the main window
main_window.protocol("WM_DELETE_WINDOW", on_closing)
main_window.mainloop()