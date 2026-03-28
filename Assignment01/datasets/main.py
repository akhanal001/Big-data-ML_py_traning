#~/usr/bin/env python

"""

CSC 410 - Assignment 01
Ashish Khanal 
SEED = 7563 -- last four digits of my student ID


"""


#This is the main.py file, it contains the main funcrtion and other functions to run experiments on different datasets using various machine learning algorithms. 
# It uses libraries such as sklearn for machine learning, and numpy for numerical operations.


"""
The main script for running experiments
"""
from sklearn import svm
from sklearn.svm import SVC
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.naive_bayes import GaussianNB, MultinomialNB, BernoulliNB
from data import get_dataset
import matplotlib.pyplot as plt
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score
from sklearn.metrics import precision_score



#Seed as last four digits of your student ID
SEED = 7563
dataset_directory = 'datasets/data' # Path to the datasets directory

def main():
    dataset = 'spam' #volcanoes #voting #spam
    schema, X, y = get_dataset(dataset, dataset_directory)
    print (len(X))
    
 
 
 
    
 
# Q1(1): volcanoes, 80/20 split, entropy; report accuracy, depth, leaves   
def q1_1():
        dataset = 'volcanoes' # #voting #spam
        schema, X, y = get_dataset(dataset, dataset_directory)

        # Split the dataset into training and testing sets 80/20 split
        # startify to maintain  orginal class ration while distribution in train and test sets. 
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=SEED, stratify=y)
        
        #Traning the decesions tree for the information entrophy also uses the random seed.
        clf = DecisionTreeClassifier(criterion="entropy", random_state=SEED)
        clf.fit(X_train, y_train)
        
        # Predicting the test set results and calculating the accuracy, depth and leaves of the tree.
        y_pred = clf.predict(X_test)
        acc= accuracy_score(y_test, y_pred)
        depth = clf.get_depth()
        leaves = clf.get_n_leaves()

        print(f"Q1(1) — volcanoes (split=80/20, criterion=entropy, seed={SEED})")

        n = len(X)
        print(f"Total={n}, Train={len(X_train)}, Test={len(X_test)}, Test ratio={len(X_test)/n:.4f}") #for cerifing the split is done in the correct way.

        print(f"Accuracy: {acc :.4f}") #4 decimal places
        print(f"Height Depth: {depth}")
        print(f"Number od the Leaves: {leaves}")

        print(f"-------------------------------------------------")

# Q1(2): voting, sweep 90/10, 70/30, 60/40, 50/50; report accuracy and precision for each split; pick the best and worst
def q1_2():
    dataset = 'voting' # #voting #spam
    schema, X, y = get_dataset(dataset, dataset_directory)

    test_size= [0.1, 0.3, 0.4, 0.5] #different split sizes to be tested for the dataset
    final_results = []
    
    for test in test_size:
        # Split the dataset into training and testing sets
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=test, random_state=SEED, stratify=y)

        clf = DecisionTreeClassifier(criterion="entropy", random_state=SEED)
        clf.fit(X_train, y_train)

        y_pred = clf.predict(X_test)
        acc = accuracy_score(y_test, y_pred) # correctiones evaluation metric
        prec = precision_score(y_test, y_pred, zero_division=0.0)  # sklearn in zero division return 0.0 not the error.
        
        # Create a label for the split ratio
        split_label = f"{int((1-test)*100)}/{int(test*100)}"
        final_results.append((split_label, acc ,prec))

    print(f"Q1(2) — voting finding the best acc (split = {test_size}, criterion=entropy, seed={SEED})")
    
    for split_label, acc, prec in final_results:
       print(f"Split: {split_label}, Accuracy: {acc:.6f}") #6 decimal places for more visablity of the differences  
       print(f"Split: {split_label}, Precision: {prec:.6f}")
       
       print (f"----------------") 
       
    max_name, max_prec, max_acc = max(final_results, key=lambda t: t[2])  #the one with the highest accuracy
    min_name, min_prec, max_acc = min(final_results, key=lambda t: t[2])  #the one with the lowest accuracy 
    
    print(f"Highest precesions:, {max_name}, {max_prec:.4f}") 
    print(f"Lowest precesions:, {min_name}, {min_prec:.4f}")
    
    
       
    print("-------------------------------------------------")






def q1_3 (): 
    # spam 80/20 split, entropy; sweep max_depth = 1..50 and plot test accuracy
    #depth vs accuracy plot; report best depth and accuracy
    dataset = 'spam' 
    schema, X, y = get_dataset(dataset, dataset_directory)

    # 80/20 split with your seed (stratify if possible)
    X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.20, random_state=SEED, stratify=y
        )
    

    depths = list(range(1, 51))  # when 1 to 51 here it covers 1 to 50
    test_acc = [] # to store the accuracy for each depth
    
    
    # Train and evaluate a decision tree for each depth within the range
    # using entropy as the criterion to measure its accuracy to the train and testdata to see the differences in the accuracy.
    for d in depths:
        clf = DecisionTreeClassifier(
            criterion="entropy",
            max_depth=d,
            random_state=SEED
        )
        clf.fit(X_train, y_train)
        y_pred = clf.predict(X_test)
        test_acc.append(accuracy_score(y_test, y_pred))

    # Plot accuracy vs depth
    plt.figure()
    plt.plot(depths, test_acc, marker="o")
    plt.xlabel("Tree depth")
    plt.ylabel("Test accuracy")
    plt.title("Q1(3) — spam (80/20, entropy)")
    plt.grid(True)
    plt.tight_layout()
    plt.savefig("accuracy_vs_depth.png", dpi=200)
    print("SAVED the accuracy_vs_depth.png")

    # Best depth
    best_i = int(np.argmax(test_acc))
    print(f"Q1(3) — spam (split=80/20, criterion=entropy, seed={SEED})")
    print(f"Best depth = {depths[best_i]}  (test acc = {test_acc[best_i]:.4f})")

    print(f"-------------------------------------------------")







def q2_1(): 
    # Q2(1): testing subsets randomly by the ratio 70/30 to train various types of NB classifiers,
    # pick up the one with the highest accuracy for each dataset.
    dataset = ['spam', 'voting', 'volcanoes']
    test_size = 0.3

    for data in dataset:
        schema, X, y = get_dataset(data, dataset_directory)

        X_train, X_test, y_train, y_test = train_test_split( X, y, test_size=test_size, random_state=SEED, stratify=y)
        results = []  # (name, acc) for this dataset



        # GaussianNB for the continuous features.
        gnb = GaussianNB()
        gnb.fit(X_train, y_train)
        y_pred = gnb.predict(X_test)
        acc = accuracy_score(y_test, y_pred)
        
        results.append(('GaussianNB', acc)) 




        # MultinomialNB as this supports the non-negative features only
        if X_train.min() >= 0:
            mnb = MultinomialNB()
            mnb.fit(X_train, y_train)
            y_pred = mnb.predict(X_test)
            acc = accuracy_score(y_test, y_pred)
            results.append(('MultinomialNB', acc))
            
        else:
            results.append(('MultinomialNB', None))   #append if the dataset contain negative values.




        # BernoulliNB for the non-ngative features only for words on onnegative features 0 or 1. 
        binarize = 0.0 if X_train.max() > 1 else None
        
        bnb = BernoulliNB(binarize=binarize)
        bnb.fit(X_train, y_train)
        y_pred = bnb.predict(X_test)
        acc = accuracy_score(y_test, y_pred)
        results.append(('BernoulliNB', acc))





        # Print per-dataset results and best
        print(f"Q2(1) — {data} (split=70/30, seed={SEED})")
        for name, a in results:
            if a is None:
                print(f"Dataset: {data}, Classifier: {name}, Accuracy: NO (requires non-negative features)") #if it have negative values.
            else:
                print(f"Dataset: {data}, Classifier: {name}, Accuracy: {a:.4f}") #

        avail = [(n, a) for n, a in results if a is not None]
        best_name, best_acc = max(avail, key=lambda t: t[1])  #the one with the highest accuracy is the best database. 
        print(f"Best for {data}: {best_name} ({best_acc:.4f})") 
        print("-------------------------------------------------")

 
 
 
 
 # voting dataset is split into 70/30 split use of the RBF kernel  penalty parameter [0.001, 0.01, 0.1, 1]. 
 # I return the best accuracy and the corresponding penalty parameter.    
def q3_1(): 
    dataset = 'voting' 
    schema, X, y = get_dataset(dataset, dataset_directory)

    # 70/30 split with your seed strafity for the better distribution of the classes in both train and test sets.
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.30,random_state=SEED, stratify=y)

    prm = [0.001, 0.01, 0.1, 1] #penalty parameters to be tested
    resutly = [] 
    
    #svrprm is the parameter in the loop
    for svrprm in prm:
        clf = svm.SVC(C=svrprm, kernel='rbf', gamma='scale' , random_state=SEED) #using the RBF kernel
        
        
        clf.fit(X_train, y_train) #clf model fitting to the train data
        y_pred = clf.predict(X_test)
        acc= accuracy_score(y_test, y_pred)
        resutly.append((svrprm, acc))
        

    print(f"Q3(1) — voting (split=70/30, kernel=RBF, seed={SEED})")
    
    # Print results for each parameter
    for svrprm, acc in resutly:
        print(f"SVC with C={svrprm}, Accuracy: {acc:.4f}")
        
    best_prm, best_acc = max(resutly, key=lambda t: t[1])  # best accuracy is the best and used for the final result. t[1] find second element as max.
    print(f"Test accuracy with prm = [0.001, 0.01, 0.1, 1]:, {best_acc:.4f}, which is, {best_prm} ")
    
    print("-------------------------------------------------")






# Q(3)_2: Voting dataset  70/30 split kernel RBF and linear both in use to evaluate the Accuracy. 
# Ploting decision boundary for both classifiers side by side report accuracy for both classifiers.
def q3_2():
    dataset = 'voting' 
    schema, X, y = get_dataset(dataset, dataset_directory)

    first_twoX = X[:, :2]  # Select the first two features for, the voating dataset.

    # 70/30 split with your seed .
    X_train, X_test, y_train, y_test = train_test_split(first_twoX, y, test_size=0.30,random_state=SEED, stratify=y)
    
    
    train_value = 1.0 #penalty parameter C for both SVM.
    
    # Create and train SVM classifiers with linear and RBF kernels.    
    svm_linear = svm.SVC(C=train_value, kernel='linear', gamma='scale' , random_state=SEED)
    svm_rbf = svm.SVC(C=train_value, kernel='rbf', gamma='scale' , random_state=SEED)
    
    # Fitting the models to the training data for both linear and rbf kernels.  
    svm_linear.fit(X_train, y_train)
    svm_rbf.fit(X_train, y_train)
     
     #linear and rbf kernel prediction on the test data.   
    linear_y_pred = svm_linear.predict(X_test)
    rbf_y_pred = svm_rbf.predict(X_test)
    
    # Calculate accuracy for both keernels.
    acc_linear = accuracy_score(y_test, linear_y_pred)
    acc_rbf = accuracy_score(y_test, rbf_y_pred)
        
    print(f"Q3(2) — voting (split=70/30, kernel=RBF and linear, seed={SEED})")
    print(f"SVC with linear kernel, Accuracy: {acc_linear:.4f}") # Acc for the linear kernel
    print(f"SVC with RBF kernel, Accuracy: {acc_rbf:.4f}") #acc the RBF kernel
    
    #decision boundary plot for both SVM classifiers . linear and RBF sepretply side by side
    x_min, x_max = first_twoX[:, 0].min() - 0.5, first_twoX[:, 0].max() + 0.5
    y_min, y_max = first_twoX[:, 1].min() - 0.5, first_twoX[:, 1].max() + 0.5
    xx, yy = np.meshgrid(np.linspace(x_min, x_max, 400),
                         np.linspace(y_min, y_max, 400))

    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for ax, (name, clf, acc) in zip(
        axes,
        [("linear", svm_linear, acc_linear), ("rbf", svm_rbf, acc_rbf)]
    ):
        Z = clf.predict(np.c_[xx.ravel(), yy.ravel()]).reshape(xx.shape)
        ax.contourf(xx, yy, Z, levels=2, alpha=0.25)
        ax.scatter(X_train[:, 0], X_train[:, 1], c=y_train, s=20, edgecolor="k", marker="o", label="train")
        ax.scatter(X_test[:, 0],  X_test[:, 1],  c=y_test,  s=40, edgecolor="k", marker="^", label="test")
        ax.set_title(f"SVM ({name}) — acc={acc:.3f}")
        ax.set_xlabel("Feature 1"); ax.set_ylabel("Feature 2")
    axes[0].legend(loc="best")
    plt.tight_layout()
    plt.savefig("q3_2_decision_boundaries.png", dpi=150)
    print("q3_2_decision_boundaries.png is created.")
    
    plt.show() # Show the plot

    



if __name__ == "__main__":
    main()
    q1_1()
    q1_2()
    q1_3()
    q2_1()
    q3_1()
    q3_2()
