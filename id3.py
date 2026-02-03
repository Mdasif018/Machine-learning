import numpy as np
import math
import csv
def read_data(filename):
    with open(filename, 'r') as csvfile:
        datareader = csv.reader(csvfile)
        headers = next(datareader)
        data = [row for row in datareader]

    return np.array(headers), np.array(data)

class Node:
    def __init__(self, attribute):
        self.attribute = attribute    
        self.children = []              
        self.answer = ""                

    def __str__(self):
        return self.attribute

def subtables(data, col, delete):
    tables = {}
    values = np.unique(data[:, col])

    for v in values:
        rows = data[data[:, col] == v]
        if delete:
            rows = np.delete(rows, col, axis=1)
        tables[v] = rows

    return values, tables


def entropy(labels):
    values, counts = np.unique(labels, return_counts=True)
    probs = counts / counts.sum()
    return -np.sum([p * math.log2(p) for p in probs if p > 0])


def gain_ratio(data, col):
    total_entropy = entropy(data[:, -1])
    values, tables = subtables(data, col, delete=False)
    split_entropy = 0
    intrinsic_value = 0
    total_size = data.shape[0]

    for v in values:
        subset = tables[v]
        ratio = subset.shape[0] / total_size
        split_entropy += ratio * entropy(subset[:, -1])
        intrinsic_value -= ratio * math.log2(ratio)

    if intrinsic_value == 0:
        return 0

    return (total_entropy - split_entropy) / intrinsic_value


def create_node(data, metadata):
    labels = np.unique(data[:, -1])

   
    if labels.size == 1:
        leaf = Node("")
        leaf.answer = labels[0]
        return leaf

    
    if data.shape[1] == 1:
        leaf = Node("")
        leaf.answer = labels[0]
        return leaf

   
    gains = [gain_ratio(data, col) for col in range(data.shape[1] - 1)]
    split = np.argmax(gains)

    node = Node(metadata[split])
    new_metadata = np.delete(metadata, split)

    values, tables = subtables(data, split, delete=True)
    for v in values:
        child = create_node(tables[v], new_metadata)
        node.children.append((v, child))

    return node



def indent(n):
    return " " * n


def print_tree(node, level=0):
    if node.answer != "":
        print(indent(level) + "→ " + node.answer)
        return

    print(indent(level) + node.attribute)
    for value, child in node.children:
        print(indent(level + 2) + f"[{value}]")
        print_tree(child, level + 4)


if __name__ == "__main__":
    metadata, data = read_data("dataset.csv")
    tree = create_node(data, metadata)
    print_tree(tree)
