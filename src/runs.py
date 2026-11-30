"""Store of the runs of a model notebook: every configuration is scored on validation, measured and saved.

Same logic as the helpers of notebook 04, in a module so the next notebooks share it. Files (in `res_dir/preds`):
`<tag>.npy` predictions and `<tag>.json` scores + resources (see resources.py). A configuration already done is skipped.
"""
import glob
import json
import os

import numpy as np
import pandas as pd

import evaluation as ev
import resources as ru


def tag_of(name, params):
    return name + "__" + "_".join(f"{k}-{v}" for k, v in params.items())


class RunStore:
    def __init__(self, res_dir, y_val, classes, y_train=None, val_df=None):
        self.dir = f"{res_dir}/preds"
        os.makedirs(self.dir, exist_ok=True)
        self.y_va, self.classes, self.K = np.asarray(y_val), list(classes), len(classes)
        self.y_tr, self.val_df = y_train, val_df
        hw = ru.current_hardware()
        self.hw = {"cpu": hw.get("cpu"), **({"gpu": hw["gpu"]} if hw.get("gpu") else {})}

    # ---- class weights
    def cw_of(self, cw, y=None):
        """None, "balanced", or "sqrt" = square root of the balanced weights (half way), for labels y (default: train)."""
        if cw == "sqrt":
            y = self.y_tr if y is None else y
            balanced = len(y) / (self.K * np.bincount(y, minlength=self.K))
            return {i: float(w) ** 0.5 for i, w in enumerate(balanced)}
        return cw

    # ---- run, store, read back
    def store(self, name, params, pred, info):
        tag = tag_of(name, params)
        pred = np.asarray(pred).astype(np.int16)
        np.save(f"{self.dir}/{tag}.npy", pred)
        meta = {"tag": tag, "model": name, "params": params, **ev.summary(self.y_va, pred, self.K), **info, **self.hw,
                "minutes": round((info["fit_s"] + info["predict_s"]) / 60, 1)}
        json.dump(meta, open(f"{self.dir}/{tag}.json", "w"))
        print(f"{tag}: macro-F1 {meta['macro_f1']:.2f} | accuracy {meta['accuracy']:.2f} | fit {info['fit_s']} s, "
              f"predict {info['predict_s']} s | {info['n_params']} parameters | {info['size_mb']} MB | +{info['peak_ram_mb']} MB RAM")
        return meta

    def is_done(self, name, params):
        f = f"{self.dir}/{tag_of(name, params)}.json"
        return os.path.exists(f) and "fit_s" in json.load(open(f))

    def run_config(self, name, params, fit, predict):
        """fit() -> model; predict(model) -> labels of the validation set. Skipped if already done."""
        if self.is_done(name, params):
            print("already done:", tag_of(name, params))
            return json.load(open(f"{self.dir}/{tag_of(name, params)}.json"))
        model, pred, info = ru.measure(fit, predict)
        del model
        return self.store(name, params, pred, info)

    def run_sk(self, name, params, make, A, B, y=None):
        """scikit-learn model: make() builds it, A / B = train / validation features, y = train labels."""
        y = self.y_tr if y is None else y
        return self.run_config(name, params, lambda: make().fit(A, y), lambda m: m.predict(B))

    def load_results(self, name=None):
        df = pd.DataFrame([json.load(open(f)) for f in sorted(glob.glob(f"{self.dir}/*.json"))])
        return df if name is None or df.empty else df[df["model"] == name]

    def best_of(self, name):
        df = self.load_results(name)
        return df.loc[df["macro_f1"].idxmax()]

    def show_grid(self, name):
        df = self.load_results(name)
        return (df.assign(params=df["params"].astype(str)).sort_values("macro_f1", ascending=False)
                  .reindex(columns=["params", "macro_f1", "accuracy", "fit_s", "predict_s", "peak_ram_mb", "n_iter", "converged"])
                  .dropna(axis=1, how="all").reset_index(drop=True))

    def load_pred(self, row):
        return np.load(f"{self.dir}/{row['tag']}.npy")

    # ---- evaluation of the best configuration of several models
    def report(self, names, title, reference=None, with_confusion=True, B=1000, seed=42):
        import matplotlib.pyplot as plt
        try:
            from IPython.display import display
        except ImportError:
            display = print
        best = {m: self.best_of(m) for m in names}
        preds = {m: self.load_pred(best[m]) for m in names}
        top = max(names, key=lambda m: best[m]["macro_f1"])
        print(title, "| best:", top)
        display(pd.DataFrame([{"model": m, "macro_f1": best[m]["macro_f1"], "accuracy": best[m]["accuracy"],
                               "fit_s": best[m]["fit_s"], "predict_s": best[m]["predict_s"],
                               "best params": str(best[m]["params"])} for m in names]).set_index("model"))
        display(ev.per_class_table(preds, self.y_va, self.classes))
        if with_confusion:
            fig, ax = plt.subplots(figsize=(6.5, 5.5))
            ev.plot_confusion(self.y_va, preds[top], self.classes, f"{top} (rows in % of the true class)", ax)
            plt.show()
            display(ev.top_confusions(self.y_va, preds[top], self.classes))
        print("paired bootstrap of macro-F1 (reference:", reference or top, ")")
        display(ev.bootstrap_macro_f1(self.y_va, preds, self.K, B=B, seed=seed, reference=reference or top))
        if self.val_df is not None and "technique_labels" in self.val_df:
            rows = []
            for m in names:
                sl = ev.strict_lenient(np.array(self.classes)[preds[m]], self.val_df["technique_label"], self.val_df["technique_labels"])
                row = {"model": m, "strict (all)": sl.loc["all papers", "strict accuracy"], "lenient (all)": sl.loc["all papers", "lenient accuracy"]}
                if "ambiguous papers" in sl.index:
                    row |= {"strict (ambiguous)": sl.loc["ambiguous papers", "strict accuracy"],
                            "lenient (ambiguous)": sl.loc["ambiguous papers", "lenient accuracy"],
                            "ambiguous papers": int(sl.loc["ambiguous papers", "papers"])}
                rows.append(row)
            display(pd.DataFrame(rows).set_index("model"))
        return best, preds
