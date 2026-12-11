import numpy as np
import matplotlib.pyplot as plt   # .pyplot is needed for plotting

# data points
x = np.array([1, 2, 3, 4, 5, 6, 7, 8])
y = np.array([3, 2, 3, 6, 7, 6, 7, 10])

# first column of ones is for the y-intercept because it is not multiplied by x, while the second column is for the slope because it is multiplied by x
A = np.column_stack([np.ones_like(x), x])

# solve (A^T A) c = A^T y
intercept, slope = np.linalg.solve(A.T @ A, A.T @ y) 
#A.T gets transverse,@ is matrix multiplication, and np.linalg.solve solves the linear equation

predicted = intercept + slope * x  # y values given by the line

print(f"y-intercept: {intercept:.3f}")
print(f"slope: {slope:.3f}")

# plot
plt.scatter(x, y, label="data")
plt.plot(x, predicted, color="orange", label="fit")
plt.xlabel("x") #names x axis
plt.ylabel("y")#names y axis
plt.vlines(x, predicted, y, color="red", linestyle="--", label="errors")
plt.title("Least squares fit: y vs x")
plt.legend()#shows the corner where the variables are labeled
plt.grid()#makes the background grid
plt.show()#makes the screen pop up with the graph