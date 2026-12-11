"""Linear Discriminant Analysis (Fisher) from scratch, SPSS-style output.
Needs only numpy (scipy optional, for the p-value).

الفكرة العامة:
  عندنا مجموعات معروفة (classes) وقياسات (variables) لكل فرد.
  نلقاو دوال تمييزية (تركيبات خطية من القياسات) تخلي المجموعات متباعدة
  على بعضها، وأفراد كل مجموعة متقاربين. بعدها نستعملوها للتصنيف.
"""
import numpy as np


class DiscriminantAnalysis:
    def __init__(self, priors="equal"):
        # priors = احتمال انتماء فرد لمجموعة قبل ما نشوفو قياساته
        #   "equal": كل المجموعات متساوية الاحتمال (هو الافتراضي في SPSS)
        #   "size" : الاحتمال حسب حجم كل مجموعة
        self.priors = priors          # "equal" (SPSS default) or "size"

    # ---------------------------------------------------------------- fit
    def fit(self, X, y):
        """التدريب: يحسب كل شيء (الدوال التمييزية، الاختبارات، دوال التصنيف).
        X : مصفوفة القياسات (n أفراد × p متغيرات)
        y : المجموعة تاع كل فرد (n قيم)"""
        X, y = np.asarray(X, float), np.asarray(y)
        self.classes_ = np.unique(y)          # أسماء المجموعات (مرتبة)
        n, p = X.shape                        # n = عدد الأفراد ، p = عدد المتغيرات
        g = len(self.classes_)                # g = عدد المجموعات
        self.n_, self.p_, self.g_ = n, p, g

        # ---- 1) المتوسطات والـ priors ----
        self.mean_ = X.mean(axis=0)           # المتوسط العام لكل متغير
        self.means_ = np.array([X[y == c].mean(axis=0) for c in self.classes_])  # متوسط كل مجموعة
        sizes = np.array([(y == c).sum() for c in self.classes_])                # حجم كل مجموعة
        self.priors_ = np.ones(g) / g if self.priors == "equal" else sizes / n

        # ---- 2) مصفوفتا التشتت (أهم جزء في الخوارزمية) ----
        # within-group (Sw) and between-group (Sb) scatter matrices
        # Sw: التشتت "داخل" المجموعات = قداش الأفراد منتشرين حول متوسط مجموعتهم (نحبوها صغيرة)
        Sw = sum((X[y == c] - m).T @ (X[y == c] - m) for c, m in zip(self.classes_, self.means_))
        # Sb: التشتت "بين" المجموعات = قداش متوسطات المجموعات بعيدة على المتوسط العام (نحبوها كبيرة)
        Sb = sum(s * np.outer(m - self.mean_, m - self.mean_) for s, m in zip(sizes, self.means_))
        Sp = Sw / (n - g)             # pooled within-group covariance (التباين المشترك داخل المجموعات)
        self.Sp_ = Sp

        # ---- 3) الدوال التمييزية ----
        # canonical discriminant functions: eigenvectors of Sw^-1 Sb
        # القيم الذاتية = قوة التمييز ، المتجهات الذاتية = معاملات الدوال
        vals, vecs = np.linalg.eig(np.linalg.solve(Sw, Sb))
        k = min(g - 1, p)                             # عدد الدوال المفيدة
        order = np.argsort(-vals.real)[:k]            # نرتبوهم من الأقوى للأضعف ونختارو k
        self.eigenvalues_ = vals.real[order]
        V = vecs.real[:, order]

        # ---- 4) تطبيع المعاملات (نفس طريقة SPSS) ----
        V = V / np.sqrt(np.diag(V.T @ Sp @ V))        # within-group variance of scores = 1
        self.coef_ = V                                # unstandardized coefficients
        self.intercept_ = -self.mean_ @ V             # constant (scores centered)

        # ---- 5) كميات للتفسير ----
        sd = np.sqrt(np.diag(Sp))                     # الانحراف المعياري داخل المجموعات
        self.std_coef_ = V * sd[:, None]              # standardized coefficients (وزن كل متغير)
        self.structure_ = (Sp @ V) / sd[:, None]      # within-group correlations (ارتباط المتغير بالدالة)
        self.explained_ = self.eigenvalues_ / self.eigenvalues_.sum() * 100        # % التباين المشروح
        self.canon_corr_ = np.sqrt(self.eigenvalues_ / (1 + self.eigenvalues_))    # الارتباط القانوني

        # ---- 6) اختبار المعنوية: Wilks' lambda + chi2 ----
        # Wilks' lambda (functions 1..k) and chi-square test
        # lambda قريب من 0 = تمييز قوي ، و p < 0.05 = الدوال معنوية
        self.wilks_ = np.array([np.prod(1 / (1 + self.eigenvalues_[i:])) for i in range(k)])
        self.df_ = np.array([(p - i) * (g - i - 1) for i in range(k)])
        self.chi2_ = -(n - 1 - (p + g) / 2) * np.log(self.wilks_)

        # ---- 7) دوال Fisher للتصنيف (دالة لكل مجموعة) ----
        # Fisher classification functions (one per group)
        B = np.linalg.solve(Sp, self.means_.T)        # p x g
        self.class_coef_ = B
        self.class_const_ = -0.5 * (self.means_.T * B).sum(axis=0) + np.log(self.priors_)
        return self

    # ------------------------------------------------------------ predict
    def transform(self, X):
        """Discriminant scores (canonical variates).
        يحوّل القياسات إلى سكورات الدوال التمييزية (تستعمل في الرسم)."""
        return np.asarray(X, float) @ self.coef_ + self.intercept_

    def predict(self, X):
        """التنبؤ: نحسبو سكور كل مجموعة لكل فرد، والفرد يتصنف في المجموعة الأكبر سكور."""
        scores = np.asarray(X, float) @ self.class_coef_ + self.class_const_
        return self.classes_[np.argmax(scores, axis=1)]

    def score(self, X, y):
        """نسبة التصنيف الصحيح (accuracy) على البيانات المعطاة."""
        return float(np.mean(self.predict(X) == np.asarray(y)))

    def confusion_matrix(self, X, y):
        """مصفوفة الالتباس: الأسطر = المجموعة الحقيقية ، الأعمدة = المتوقعة.
        القطر = التصنيفات الصحيحة ، وخارج القطر = الأخطاء."""
        y = np.asarray(y)
        pred = self.predict(X)
        return np.array([[np.sum((y == a) & (pred == b)) for b in self.classes_] for a in self.classes_])

    def loo_accuracy(self, X, y):
        """Leave-one-out cross-validation (SPSS 'cross-validated' table).
        نحيو فرد واحد، ندربو النموذج على الباقي، نتنبؤو بالفرد المحيّ،
        ونعاودو لكل الأفراد. هذا تقييم أصدق لأن الفرد ما شاركش في التدريب."""
        X, y = np.asarray(X, float), np.asarray(y)
        ok = 0
        for i in range(len(y)):
            m = np.ones(len(y), bool)
            m[i] = False                              # نستثنيو الفرد i
            ok += DiscriminantAnalysis(self.priors).fit(X[m], y[m]).predict(X[i:i + 1])[0] == y[i]
        return ok / len(y)

    # ------------------------------------------------------------ report
    def summary(self, X, y, names=None):
        """يطبع التقرير الكامل بشكل SPSS (eigenvalues, Wilks, المعاملات, التصنيف)."""
        names = names or [f"x{i + 1}" for i in range(self.p_)]
        np.set_printoptions(precision=3, suppress=True)

        # القيم الذاتية: قوة كل دالة ونسبة التباين اللي تشرحه
        print("Eigenvalues")
        for i, (e, pc, r) in enumerate(zip(self.eigenvalues_, self.explained_, self.canon_corr_), 1):
            print(f"  Function {i}: eigenvalue={e:.3f}  % variance={pc:.1f}  canonical corr={r:.3f}")

        # اختبار Wilks: هل الدوال معنوية إحصائياً؟ (p-value تحتاج scipy)
        print("Wilks' Lambda")
        for i, (w, c, d) in enumerate(zip(self.wilks_, self.chi2_, self.df_), 1):
            try:
                from scipy.stats import chi2
                pv = f"{chi2.sf(c, d):.4f}"
            except ImportError:
                pv = "n/a"
            print(f"  Functions {i} to {self.g_ - 1}: lambda={w:.4f}  chi2={c:.3f}  df={d}  p={pv}")

        # المعاملات المعيارية: أي متغير له الوزن الأكبر في كل دالة
        print("\nStandardized canonical coefficients")
        for nme, row in zip(names, self.std_coef_):
            print(f"  {nme:12s}", row)

        # مصفوفة البنية: ارتباط كل متغير بكل دالة (تساعد على تفسير الدالة)
        print("Structure matrix")
        for nme, row in zip(names, self.structure_):
            print(f"  {nme:12s}", row)

        # نتائج التصنيف
        print("\nClassification (rows = actual, columns = predicted)")
        print(self.confusion_matrix(X, y))
        print(f"Accuracy: {self.score(X, y) * 100:.1f}%   |   Cross-validated (LOO): "
              f"{self.loo_accuracy(X, y) * 100:.1f}%")


# ينفذ فقط إذا شغلنا الملف مباشرة (python3 discriminant.py)، ولا ينفذ عند الاستيراد من app.py
if __name__ == "__main__":
    from sklearn.datasets import load_iris           # only to get sample data
    d = load_iris()
    model = DiscriminantAnalysis().fit(d.data, d.target)
    model.summary(d.data, d.target, d.feature_names)