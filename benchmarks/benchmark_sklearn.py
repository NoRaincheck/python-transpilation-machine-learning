import time
import warnings
import numpy as np

warnings.filterwarnings("ignore")


def bench(fn, n_runs=3):
    times = []
    for _ in range(n_runs):
        t0 = time.perf_counter()
        fn()
        times.append(time.perf_counter() - t0)
    return sorted(times)[len(times) // 2]


def main():
    np.random.seed(42)
    from nidhogg.ndlib import NdArray

    results = []
    N = 1000

    X = np.random.randn(N, 10).astype(np.float32)
    y_reg = (X @ np.array([1, 2, 3, 0.5, -1, 0, 0, 0, 0, 0], dtype=np.float32) + 0.1 * np.random.randn(N).astype(np.float32))
    y_clf = (y_reg > 0).astype(np.float32)
    y_int = np.random.randint(0, 3, N).astype(np.float32)

    X_nd = NdArray.from_numpy(X)
    y_reg_nd = NdArray.from_numpy(y_reg)
    y_clf_nd = NdArray.from_numpy(y_clf)
    y_int_nd = NdArray.from_numpy(y_int)

    def run(name, ours_fn, sk_fn, n=N):
        t1 = bench(ours_fn)
        t2 = bench(sk_fn)
        ratio = t1 / t2 if t2 > 0 else 0
        results.append((name, n, t1 * 1000, t2 * 1000, ratio))

    from nidhogg.sklearn.preprocessing import StandardScaler, MinMaxScaler, LabelEncoder
    from sklearn.preprocessing import StandardScaler as SkScaler, MinMaxScaler as SkMinMax, LabelEncoder as SkLE

    run("StandardScaler", lambda: StandardScaler().fit_transform(X_nd), lambda: SkScaler().fit_transform(X))
    run("MinMaxScaler", lambda: MinMaxScaler().fit_transform(X_nd), lambda: SkMinMax().fit_transform(X))
    run("LabelEncoder", lambda: LabelEncoder().fit_transform(y_int_nd), lambda: SkLE().fit_transform(y_int.astype(int)))

    from nidhogg.sklearn.linear_model import LinearRegression, LogisticRegression, Ridge, SGDClassifier, Perceptron
    from sklearn.linear_model import LinearRegression as SkLR, LogisticRegression as SkLogR, Ridge as SkRidge, SGDClassifier as SkSGD, Perceptron as SkPerc

    run("LinearRegression", lambda: LinearRegression(lr=0.01, n_iter=200).fit(X_nd, y_reg_nd), lambda: SkLR().fit(X, y_reg))
    run("Ridge", lambda: Ridge(alpha=1.0, lr=0.01, n_iter=200).fit(X_nd, y_reg_nd), lambda: SkRidge(alpha=1.0).fit(X, y_reg))
    run("LogisticRegression", lambda: LogisticRegression(lr=0.1, n_iter=50).fit(X_nd, y_clf_nd), lambda: SkLogR(max_iter=50).fit(X, y_clf.astype(int)))
    run("SGDClassifier", lambda: SGDClassifier(lr=0.01, n_iter=50).fit(X_nd, y_clf_nd), lambda: SkSGD(max_iter=50).fit(X, y_clf.astype(int)))
    run("Perceptron", lambda: Perceptron(lr=1.0, n_iter=10).fit(X_nd, y_clf_nd), lambda: SkPerc(max_iter=10).fit(X, y_clf.astype(int)))

    from nidhogg.sklearn.naive_bayes import GaussianNB
    from sklearn.naive_bayes import GaussianNB as SkGNB

    run("GaussianNB", lambda: GaussianNB().fit(X_nd, y_int_nd), lambda: SkGNB().fit(X, y_int.astype(int)))

    from nidhogg.sklearn.neighbors import KNeighborsClassifier
    from sklearn.neighbors import KNeighborsClassifier as SkKNN

    run("KNeighborsClassifier", lambda: KNeighborsClassifier(n_neighbors=5).fit(X_nd, y_int_nd), lambda: SkKNN(n_neighbors=5).fit(X, y_int.astype(int)))

    from nidhogg.sklearn.cluster import KMeans
    from sklearn.cluster import KMeans as SkKMeans

    run("KMeans", lambda: KMeans(n_clusters=5, n_init=3, random_state=42).fit(X_nd), lambda: SkKMeans(n_clusters=5, n_init=3, random_state=42).fit(X))

    from nidhogg.sklearn.decomposition import PCA
    from sklearn.decomposition import PCA as SkPCA

    run("PCA", lambda: PCA(n_components=5).fit_transform(X_nd), lambda: SkPCA(n_components=5).fit_transform(X))

    from nidhogg.sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
    from sklearn.tree import DecisionTreeClassifier as SkDTC, DecisionTreeRegressor as SkDTR

    run("DecisionTreeClassifier", lambda: DecisionTreeClassifier(max_depth=5).fit(X_nd, y_int_nd), lambda: SkDTC(max_depth=5, random_state=42).fit(X, y_int.astype(int)))
    run("DecisionTreeRegressor", lambda: DecisionTreeRegressor(max_depth=5).fit(X_nd, y_reg_nd), lambda: SkDTR(max_depth=5, random_state=42).fit(X, y_reg))

    from nidhogg.sklearn.ensemble import RandomForestClassifier, RandomForestRegressor, GradientBoostingClassifier, GradientBoostingRegressor
    from sklearn.ensemble import RandomForestClassifier as SkRFC, RandomForestRegressor as SkRFR, GradientBoostingClassifier as SkGBC, GradientBoostingRegressor as SkGBR

    run("RandomForestClassifier", lambda: RandomForestClassifier(n_estimators=10, max_depth=5, random_state=42).fit(X_nd, y_int_nd), lambda: SkRFC(n_estimators=10, max_depth=5, random_state=42).fit(X, y_int.astype(int)))
    run("RandomForestRegressor", lambda: RandomForestRegressor(n_estimators=10, max_depth=5, random_state=42).fit(X_nd, y_reg_nd), lambda: SkRFR(n_estimators=10, max_depth=5, random_state=42).fit(X, y_reg))
    run("GradientBoostingClassifier", lambda: GradientBoostingClassifier(n_estimators=10, max_depth=3, learning_rate=0.1).fit(X_nd, y_clf_nd), lambda: SkGBC(n_estimators=10, max_depth=3, learning_rate=0.1, random_state=42).fit(X, y_clf.astype(int)))
    run("GradientBoostingRegressor", lambda: GradientBoostingRegressor(n_estimators=10, max_depth=3, learning_rate=0.1).fit(X_nd, y_reg_nd), lambda: SkGBR(n_estimators=10, max_depth=3, learning_rate=0.1, random_state=42).fit(X, y_reg))

    from nidhogg.sklearn.svm import LinearSVC
    from sklearn.svm import LinearSVC as SkLSVC

    run("LinearSVC", lambda: LinearSVC(C=1.0, lr=0.01, n_iter=100).fit(X_nd, y_clf_nd), lambda: SkLSVC(C=1.0, max_iter=100, random_state=42).fit(X, y_clf.astype(int)))

    print()
    print(f"{'Algorithm':<30} {'N':>6} {'Ours (ms)':>11} {'sklearn':>11} {'Ratio':>8}")
    print("-" * 70)
    for name, n, t1, t2, ratio in results:
        print(f"{name:<30} {n:>6} {t1:>10.2f} {t2:>10.2f} {ratio:>7.1f}x")

    ratios = [r[4] for r in results]
    print()
    print(f"Total: {len(results)} benchmarks")
    print(f"Average ratio (ours/sklearn): {sum(ratios)/len(ratios):.1f}x slower")
    print(f"Fastest: {min(ratios):.1f}x ({results[[i for i,r in enumerate(results) if r[4]==min(ratios)][0]][0]})")
    print(f"Slowest: {max(ratios):.1f}x ({results[[i for i,r in enumerate(results) if r[4]==max(ratios)][0]][0]})")


if __name__ == "__main__":
    main()
