"""Refit the selected tree, check it against outputs/, and write app/model.js for the web app."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.tree import DecisionTreeClassifier

ROOT = Path(__file__).resolve().parent.parent
data = pd.read_csv(ROOT / 'data' / 'online_shoppers_intention.csv')
y, X = data['Revenue'].astype(int), data.drop(columns='Revenue')
categorical = ['Month', 'OperatingSystems', 'Browser', 'Region', 'TrafficType', 'VisitorType', 'Weekend']
numeric = [c for c in X if c not in categorical]
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.20, stratify=y, random_state=42)

tree = Pipeline([
    ('preprocess', ColumnTransformer([
        ('numeric', 'passthrough', numeric),
        ('categorical', OneHotEncoder(handle_unknown='ignore', sparse_output=False), categorical)])),
    ('model', DecisionTreeClassifier(criterion='gini', max_depth=5, min_samples_leaf=20, random_state=42)),
]).fit(X_train, y_train)

# The published predictions must come out unchanged
saved = pd.read_csv(ROOT / 'outputs' / 'test_predictions.csv').set_index('source_row')
offset = 0 if X_test.index.isin(saved.index).all() else 1
saved = saved.loc[X_test.index + offset]
assert np.allclose(saved['Decision Tree_probability'], tree.predict_proba(X_test)[:, 1])

# Node = [sessions, purchases] for a leaf, plus [column, threshold or category, left, right] for a split
columns, fitted = list(X.columns), tree['model'].tree_
names = [n.split('__')[1] for n in tree['preprocess'].get_feature_names_out()]
nodes = []
for i in range(fitted.node_count):
    size, share = int(fitted.n_node_samples[i]), fitted.value[i][0][1] / fitted.value[i][0].sum()
    node = [size, round(float(share) * size)]
    if fitted.children_left[i] >= 0:
        name = names[fitted.feature[i]]
        if name in numeric:
            node += [columns.index(name), float(fitted.threshold[i])]
        else:
            source = next(c for c in categorical if name.startswith(c + '_'))
            node += [columns.index(source), name[len(source) + 1:]]
        node += [int(fitted.children_left[i]), int(fitted.children_right[i])]
    nodes.append(node)


def plain(v):
    if isinstance(v, float):
        return round(v, 9)
    return str(v) if isinstance(v, (str, bool, np.bool_)) else int(v)


model = {
    'cols': columns,
    'A': nodes,
    'T': [[plain(v) for v in row] + [int(t)] for row, t in zip(X_test.itertuples(index=False), y_test)],
    'K': [round(p * 3) for p in saved['KNN_probability']],   # KNN (k=3) votes for a purchase
}
(ROOT / 'app' / 'model.js').write_text('const MODEL=' + json.dumps(model, separators=(',', ':')) + ';\n')
print('Wrote app/model.js:', len(nodes), 'nodes,', len(model['T']), 'test sessions')
