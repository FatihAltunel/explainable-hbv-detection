# src/optimization.py

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score
from config import RANDOM_STATE, CV_SPLIT

class BinaryDBO:
    """Binary Dung Beetle Optimizer for Feature Selection"""
    def __init__(self, num_agents, max_iter, X, y):
        self.num_agents = num_agents
        self.max_iter = max_iter
        self.X = X.values if isinstance(X, pd.DataFrame) else X
        self.y = y.values if isinstance(y, pd.Series) else y
        self.num_features = X.shape[1]
        self.beetles = np.random.randint(2, size=(num_agents, self.num_features))
        self.best_pos = np.zeros(self.num_features)
        self.best_score = -np.inf
        self.eval_model = RandomForestClassifier(n_estimators=50, max_depth=3, random_state=RANDOM_STATE)

    def fitness(self, position):
        selected = np.where(position == 1)[0]
        if len(selected) == 0: 
            return -1.0
        X_subset = self.X[:, selected]
        scores = cross_val_score(self.eval_model, X_subset, self.y, cv=CV_SPLIT, scoring='roc_auc')
        penalty = 0.01 * (len(selected) / self.num_features)
        return scores.mean() - penalty

    def optimize(self):
        print(f"Starting Dung Beetle Optimization ({self.max_iter} Iterations)...")
        for t in range(self.max_iter):
            for i in range(self.num_agents):
                score = self.fitness(self.beetles[i])
                if score > self.best_score:
                    self.best_score = score
                    self.best_pos = self.beetles[i].copy()

            for i in range(self.num_agents):
                for j in range(self.num_features):
                    X_new = self.beetles[i, j] + 0.3 * (self.beetles[i, j] - self.best_pos[j]) + np.random.randn()
                    sigmoid = 1 / (1 + np.exp(-10 * (X_new - 0.5)))
                    self.beetles[i, j] = 1 if np.random.rand() < sigmoid else 0
            print(f"  Iteration {t+1}/{self.max_iter} | Best AUC-Penalty Score: {self.best_score:.4f} | Features Selected: {int(sum(self.best_pos))}")
        return self.best_pos


class BinaryWOA:
    """Binary Whale Optimization Algorithm for Feature Selection"""
    def __init__(self, num_whales, max_iter, X, y):
        self.num_whales = num_whales
        self.max_iter = max_iter
        self.X = X.values if isinstance(X, pd.DataFrame) else X
        self.y = y.values if isinstance(y, pd.Series) else y
        self.num_features = X.shape[1]
        self.whales = np.random.randint(2, size=(num_whales, self.num_features))
        self.best_whale = np.zeros(self.num_features)
        self.best_score = -np.inf
        self.model = LogisticRegression(max_iter=500, random_state=RANDOM_STATE)

    def fitness(self, position):
        selected_features = np.where(position == 1)[0]
        if len(selected_features) == 0: 
            return -1.0
        X_subset = self.X[:, selected_features]
        scores = cross_val_score(self.model, X_subset, self.y, cv=CV_SPLIT, scoring='f1')
        penalty = 0.001 * (len(selected_features) / self.num_features)
        return scores.mean() - penalty

    def optimize(self):
        print(f"Starting Whale Optimization Algorithm ({self.max_iter} Iterations)...")
        for t in range(self.max_iter):
            for i in range(self.num_whales):
                score = self.fitness(self.whales[i])
                if score > self.best_score:
                    self.best_score = score
                    self.best_whale = self.whales[i].copy()

            a = 2 - t * (2 / self.max_iter)
            for i in range(self.num_whales):
                r1, r2 = np.random.rand(), np.random.rand()
                A = 2 * a * r1 - a
                C = 2 * r2
                p = np.random.rand()

                for j in range(self.num_features):
                    if p < 0.5:
                        if abs(A) >= 1:
                            rand_leader_idx = np.random.randint(0, self.num_whales)
                            X_rand = self.whales[rand_leader_idx]
                            D_X_rand = abs(C * X_rand[j] - self.whales[i, j])
                            new_position = X_rand[j] - A * D_X_rand
                        else:
                            D_Leader = abs(C * self.best_whale[j] - self.whales[i, j])
                            new_position = self.best_whale[j] - A * D_Leader
                    else:
                        distance2Leader = abs(self.best_whale[j] - self.whales[i, j])
                        l = (np.random.rand() - 0.5) * 2
                        new_position = distance2Leader * np.exp(l) * np.cos(l * 2 * np.pi) + self.best_whale[j]

                    sigmoid = 1 / (1 + np.exp(-10 * (new_position - 0.5)))
                    self.whales[i, j] = 1 if np.random.rand() < sigmoid else 0
            print(f"  Iteration {t+1}/{self.max_iter} | Best F1-Penalty Score: {self.best_score:.4f} | Features Selected: {sum(self.best_whale)}")
        return self.best_whale