import pandas as pd
import matplotlib.pyplot as plt

data = pd.read_csv('hours_vs_score.csv')
print(data.head())

def gradient_descent(m_now, b_now, data, learning_rate):
    m_gradient = 0
    b_gradient = 0
    N = len(data)
    
    for index, row in data.iterrows():
        x = row['Hours_Studied']
        y = row['Exam_Score']
        prediction = (m_now * x) + b_now
        error = y - prediction
        m_gradient += (-2/N) * x * error
        b_gradient += (-2/N) * error
    
    m_new = m_now - (learning_rate * m_gradient)
    b_new = b_now - (learning_rate * b_gradient)
    
    return m_new, b_new

m = 0
b = 0
learning_rate = 0.0001
iterations = 1000

for i in range(iterations):
    m, b = gradient_descent(m, b, data, learning_rate)

print(m,b)

data["predicted_score"] = m * data["Hours_Studied"] + b
data["Residual"] = data["Exam_Score"] - data["predicted_score"]
n = len(data)
RSS = sum(data["Residual"] ** 2)
TSS = sum((data["Exam_Score"] - data["Exam_Score"].mean ()) ** 2)

R_squared = 1 - (RSS / TSS)
print("R-squared:", R_squared)

plt.scatter(data['Hours_Studied'], data['Exam_Score'], color='blue', label='Data Points')
plt.plot(data['Hours_Studied'], m * data['Hours_Studied'] + b, color='red', label='Regression Line')
plt.show()


