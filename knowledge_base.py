import random

import pandas as pd
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.metrics import accuracy_score, classification_report
import matplotlib.pyplot as plt
import joblib

import utils


def get_optimal_agent(row):
    if row['expert_score'] >= row['rule_score']:
        return 0
    else:
        return 1

    # if row['expert_efficiency'] > row['rule_efficiency']:
    #     return 'expert'
    # else:
    #     return 'rule'


def main(seeds):
    train_start = 0
    train_end = 10000
    test_start = 10000
    test_end = 100000

    train_data_file = f'summarize_{train_start}_{train_end}.csv'
    test_data_file = f'summarize_{test_start}_{test_end}.csv'
    train_df = pd.read_csv(train_data_file)
    test_df = pd.read_csv(test_data_file)
    train_df['label'] = train_df.apply(get_optimal_agent, axis=1)
    # train_df['label'] = (train_df['optimal_agent'] == 'expert').astype(int)
    test_df['label'] = test_df.apply(get_optimal_agent, axis=1)
    # test_df['label'] = (test_df['optimal_agent'] == 'expert').astype(int)

    feature_file = f'feature_{train_start}_{test_end}.pkl.zst'
    feature_df = pd.DataFrame(utils.import_object(feature_file))
    x = pd.get_dummies(feature_df)
    x_train = x.loc[train_start:train_end - 1]
    x_test = x.loc[test_start:test_end]

    y_train = train_df['label']
    y_test = test_df['label']

    for seed in seeds:
        dt_classifier = DecisionTreeClassifier(max_depth=10, random_state=seed)
        dt_classifier.fit(x_train, y_train)

        y_pred = dt_classifier.predict(x_test)
        with open(f'result_dt/pred_{seed}.txt', 'w') as f:
            for pred in y_pred:
                f.write(str(pred))
                f.write('\n')

        accuracy = accuracy_score(y_test, y_pred)

        print(f"\n모델 정확도: {accuracy:.4f}")
        print("\n분류 리포트:\n", classification_report(y_test, y_pred, target_names=['expert', 'rule']))

        # plt.figure(figsize=(50, 12))
        # plot_tree(dt_classifier, feature_names=[str(i) for i in x_train.columns], class_names=['expert', 'rule'],
        #           filled=True, rounded=True, fontsize=8)
        # plt.title("Decision Tree for Optimal Agent Selection", fontsize=20)
        # plt.savefig("decision_tree.png")
        # plt.show()

        joblib.dump(dt_classifier, f'result_dt/model_{seed}.pth')

if __name__ == "__main__":
    seeds = list(range(42, 52))
    main(seeds)
