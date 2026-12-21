from pathlib import Path
import matplotlib.pyplot as plt

def make_saver(project_root, stage):
    """stage = 'eda' | 'preprocessing' | 'feature_engineering' | 'modeling'"""
    out = Path(project_root) / "results" / stage
    out.mkdir(parents=True, exist_ok=True)
    counter = {"n": 0}

    def save_fig(name=None, dpi=300):
        counter["n"] += 1
        name = name or f"fig_{counter['n']:02d}"
        plt.savefig(out / f"{name}.png", dpi=dpi, bbox_inches="tight")
        plt.show()

    def save_table(df, name, index=True):
        df.to_csv(out / f"{name}.csv", index=index)

    return save_fig, save_table