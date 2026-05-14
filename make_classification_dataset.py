from sklearn.datasets import make_classification
from sklearn.metrics import accuracy_score , f1_score , recall_score , precision_score , roc_curve , auc
from sklearn.ensemble import  RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection  import train_test_split
import matplotlib.pyplot as plt


x,y = make_classification(n_samples=1000,
                          n_features=5,
                          n_classes=2,
                          weights=[0.95,0.05])

print(x.shape)

x_train , x_test , y_train , y_test =  train_test_split(x,y , test_size=0.2 , random_state=42)

tree_model = DecisionTreeClassifier(criterion="entropy")
tree_model.fit(x_train,y_train)



RF = RandomForestClassifier(n_estimators=100 , max_depth=5 , random_state=42)
RF.fit(x_train,y_train)



threshold = [0.3 , 0.7 , 0.5,0.9]

tree_proba = tree_model.predict_proba(x_test)[:,1]

for t in threshold:
    pred_t = (tree_proba >= t).astype(int)
    print(f"\nthreshold :{t}")
    print("Tree Accuracy :",accuracy_score(y_test , pred_t)*100)
    print("Precision_tree :",precision_score(y_test , pred_t))
    print("Recall_tree :",recall_score(y_test , pred_t))
    print("f1_tree:",f1_score(y_test , pred_t))


print("\n")
rf_proba = RF.predict_proba(x_test)[:,1]
for t in threshold:
    pred_rf = (rf_proba>= t).astype(int)
    print(f"\nthreshold :{t}")
    print("Accuracy RF :", accuracy_score(y_test , pred_rf)*100)
    print("precision_RF :",precision_score(y_test , pred_rf))
    print("Recall_RF :",recall_score(y_test , pred_rf))
    print("F1_RF :",f1_score(y_test , pred_rf))



fpr_tree , tpr_tree , _ = roc_curve(y_test , tree_proba)
ruc_auc_tree = auc(fpr_tree , tpr_tree)

fpr_rf , tpr_rf, _ = roc_curve(y_test , rf_proba)
ruc_auc_rf = auc(fpr_rf , tpr_rf)

plt.figure(figsize=(10,7))
plt.plot(fpr_tree , tpr_tree , color="blue", lw=2,
         label=f"Decision Tree (AUC{ruc_auc_tree:.2f})")
plt.plot(fpr_rf , tpr_rf , color="red", lw=2,
         label=f"Random Forrest (AUC{ruc_auc_rf:.2f})")

plt.plot([0,1], [0,1], color="green", lw=2 , linestyle ="--")
plt.xlim([0.0 , 1.0])
plt.ylim([0.0 , 1.05])
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.legend(loc="lower right")

plt.show()
