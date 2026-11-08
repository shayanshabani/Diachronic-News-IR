"""
Part 2.6 - The pretrained Google News model's view of the target words.

GN neighbours are searched only among words of M1's vocabulary (mapped to GN with
the lookup rule of 2.4), so they are comparable with M1/M2 neighbour lists. To
make the comparison exact, all three models search the SAME candidate set

    C = { w in M1 vocab : lookup(w) is in GN  and  w occurs >= 10 times in P2 },

a subset of M1's vocabulary. Any difference between the three neighbour lists is
then caused by the models, never by different candidate words. (The P2 condition
removes the stale, never-updated vectors from M2, see drift.py.)

Author : Mohammadshayan Shabani (22601496) - CS533 - m.shabani@bilkent.edu.tr
"""
import pandas as pd
from scipy.stats import wilcoxon

from config import NN_K
from part2.embeddings import gn_key
from part2.space import Space, nn_overlap


class GNView:
    def __init__(self, gn_kv, m1: Space, m2: Space, p2_vocab):
        self.gn_kv = gn_kv
        p2 = set(p2_vocab)
        gn_all = Space.from_gn(gn_kv, m1.words, gn_key)          # M1 vocab ∩ GN
        cand = [w for w in gn_all.words if w in p2]
        self.cand = cand
        self.gn = gn_all.restrict(cand)
        self.m1 = m1.restrict(cand)
        self.m2_cand = m2.restrict(cand)
        self.m1_full, self.m2_full = m1, m2
        self.stats = {"M1_vocab": len(m1), "M1_vocab_in_GN": len(gn_all),
                      "candidate_set_C": len(cand)}

    def lookup_table(self, words) -> pd.DataFrame:
        """Which GN entry the lookup rule picks for each word (and whether the
        other casings exist too)."""
        rows = []
        for w in words:
            k = gn_key(self.gn_kv, w)
            forms = [f for f in (w, w.capitalize(), w.upper()) if f in self.gn_kv.key_to_index]
            rows.append({"word": w, "GN key used": k or "(not found)",
                         "forms in GN": ", ".join(dict.fromkeys(forms)),
                         "GN rank": self.gn_kv.key_to_index.get(k, None) if k else None})
        return pd.DataFrame(rows).set_index("word")

    def _gn_neighbours(self, word: str, key: str, k: int):
        return self.gn.nearest_words(self.gn_kv[key], k, exclude=[word])

    def compare(self, words, k: int = NN_K) -> tuple:
        """Per word: GN / M1 / M2 top-k within C and the pairwise NN@k."""
        rows, lists = [], {}
        for w in words:
            key = gn_key(self.gn_kv, w)
            if key is None or w not in self.m1_full or w not in self.m2_full:
                continue
            g = self._gn_neighbours(w, key, k)
            a = self.m1.nearest_words(self.m1_full[w], k, exclude=[w])
            b = self.m2_cand.nearest_words(self.m2_full[w], k, exclude=[w])
            lists[w] = {"GN": g, "M1": a, "M2": b}
            rows.append({"word": w, "GN key": key,
                         "NN@10(GN,M1)": nn_overlap(g, a), "NN@10(GN,M2)": nn_overlap(g, b),
                         "NN@10(M1,M2)": nn_overlap(a, b)})
        df = pd.DataFrame(rows).set_index("word")
        df["closer to"] = (df["NN@10(GN,M1)"] - df["NN@10(GN,M2)"]).map(
            lambda d: "P1 (M1)" if d > 0 else "P2 (M2)" if d < 0 else "tie")
        return df, lists

    @staticmethod
    def summary(df: pd.DataFrame, groups: pd.Series) -> pd.DataFrame:
        """Mean overlaps per word group, and a paired Wilcoxon test of
        NN@10(GN,M1) vs NN@10(GN,M2) over the words."""
        d = df.join(groups)
        rows = []
        for name, g in [("all", d)] + list(d.groupby("group")):
            diff = g["NN@10(GN,M1)"] - g["NN@10(GN,M2)"]
            try:
                p = wilcoxon(g["NN@10(GN,M1)"], g["NN@10(GN,M2)"]).pvalue if (diff != 0).any() else 1.0
            except ValueError:
                p = float("nan")
            rows.append({"words": name, "n": len(g),
                         "mean NN@10(GN,M1)": g["NN@10(GN,M1)"].mean(),
                         "mean NN@10(GN,M2)": g["NN@10(GN,M2)"].mean(),
                         "mean NN@10(M1,M2)": g["NN@10(M1,M2)"].mean(),
                         "#closer to M1": int((diff > 0).sum()),
                         "#closer to M2": int((diff < 0).sum()),
                         "#ties": int((diff == 0).sum()),
                         "Wilcoxon p (GN-M1 vs GN-M2)": p})
        return pd.DataFrame(rows).set_index("words")

    def casing_table(self, words, k: int = 8) -> pd.DataFrame:
        """For words whose lower-case form exists in GN although a capitalised
        form does too (apple / Apple), show both views: case-sensitivity decides
        which sense GN 'sees'."""
        rows = []
        for w in words:
            alts = [f for f in (w.capitalize(), w.upper()) if f != w and f in self.gn_kv.key_to_index]
            if gn_key(self.gn_kv, w) != w or not alts or w not in self.m1_full:
                continue
            a = self.m1.nearest_words(self.m1_full[w], NN_K, exclude=[w])
            b = self.m2_cand.nearest_words(self.m2_full[w], NN_K, exclude=[w])
            for form in [w] + alts[:1]:
                g = self._gn_neighbours(w, form, NN_K)
                rows.append({"word": w, "GN form": form,
                             f"GN top-{k} (within C)": ", ".join(g[:k]),
                             "NN@10 with M1": nn_overlap(g, a), "NN@10 with M2": nn_overlap(g, b)})
        return pd.DataFrame(rows).set_index(["word", "GN form"])

    @staticmethod
    def casing_summary(casing: pd.DataFrame, groups: pd.Series) -> pd.DataFrame:
        """Mean NN@10 with M1 / M2 when GN is queried with the lower-case form
        (our lookup rule) vs. the capitalised form, per word group."""
        d = casing.reset_index()
        d["form"] = (d["GN form"] == d["word"]).map({True: "lower-case (rule)", False: "capitalised"})
        d["group"] = d["word"].map(groups)
        out = d.groupby(["group", "form"])[["NN@10 with M1", "NN@10 with M2"]].mean()
        out["n words"] = d.groupby(["group", "form"]).size()
        return out
