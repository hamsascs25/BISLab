

# Desired gene expression levels
target = [10, 20, 30]

# Gene expression after chemical treatment
chemicals = {
    "Chemical A": [8, 18, 25],
    "Chemical B": [10, 19, 29],
    "Chemical C": [5, 15, 20]
}

best = None
min_error = float('inf')

for chemical, genes in chemicals.items():

    error = sum(abs(target[i] - genes[i])
                for i in range(len(target)))

    print(chemical, "Error:", error)

    if error < min_error:
        min_error = error
        best = chemical

print("Optimal Chemical:", best)
