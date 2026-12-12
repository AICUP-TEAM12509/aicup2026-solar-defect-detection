"""Training-only reason taxonomy/medoids. Contents are private runtime artifacts."""
from collections import Counter
import numpy as np


class ReasonMatrix:
    def __init__(self,texts,scores):
        self.texts=list(texts);self.index={t:i for i,t in enumerate(texts)};self.scores=np.asarray(scores)
        if self.scores.shape!=(len(texts),len(texts)):raise ValueError('Reason matrix shape mismatch')
    def block(self,a,b):return self.scores[np.ix_([self.index[t] for t in a],[self.index[t] for t in b])]
    def medoid(self,texts):
        counts=Counter(texts);unique=sorted(counts);s=self.block(unique,unique);weights=np.array([counts[t] for t in unique])
        means=(s@weights-np.diag(s))/max(1,weights.sum()-1)
        return unique[int(np.argmax(means))]
    def single(self,reason,references):
        return float(self.block([reason],references).max()) if references else 0.

    def max_reference_utilities(self, texts, reference_count=None):
        """Local proxy: exclude ALL copies of the candidate from references.

        None uses every other distinct sentence. An integer k computes the exact
        expected maximum of k IID draws from the remaining instance frequencies.
        Neither distribution claims to be the unpublished official reference set.
        """
        if reference_count is not None and (isinstance(reference_count, bool) or not isinstance(reference_count, int) or reference_count < 1):
            raise ValueError('reference_count must be a positive integer or None')
        counts = Counter(texts); unique = sorted(counts)
        if not unique:
            raise ValueError('No candidate sentences')
        scores = self.block(unique, unique)
        weights = np.array([counts[t] for t in unique], dtype=float)
        utilities = []
        for i in range(len(unique)):
            keep = np.arange(len(unique)) != i
            if not keep.any():
                utilities.append(float(scores[i, i])); continue
            values, w = scores[i, keep], weights[keep]
            if reference_count is None:
                utilities.append(float(values.max())); continue
            order = np.argsort(values, kind='stable')
            cdf = np.cumsum(w[order]) / w.sum()
            masses = cdf ** reference_count - np.r_[0., cdf[:-1] ** reference_count]
            utilities.append(float(values[order] @ masses))
        return unique, np.array(utilities)

    def max_reference_medoid(self, texts, reference_count=None):
        """Maximise the explicit local max-reference objective, stable on ties."""
        texts = list(texts)
        unique, utilities = self.max_reference_utilities(texts, reference_count)
        previous = self.medoid(texts)
        eligible = np.flatnonzero(utilities >= utilities.max() - 1e-6)
        if unique.index(previous) in eligible:
            return previous
        counts = Counter(texts)
        weights = np.array([counts[t] for t in unique])
        scores = self.block(unique, unique)
        centrality = scores @ weights - np.diag(scores)
        return unique[int(eligible[np.argmax(centrality[eligible])])]


class ReasonProxy:
    def __init__(self,matrix,training_texts,clusters=5):
        from sklearn.cluster import AgglomerativeClustering
        self.matrix=matrix;unique=sorted(set(training_texts));counts=Counter(training_texts)
        if not unique:raise ValueError('No training reasons for proxy')
        similarities=matrix.block(unique,unique)
        distance=np.maximum(0,1-(similarities+similarities.T)/2);np.fill_diagonal(distance,0)
        k=min(clusters,len(unique))
        labels=AgglomerativeClustering(n_clusters=k,metric='precomputed',linkage='average').fit_predict(distance) if k>1 else np.zeros(len(unique),int)
        self.references={int(c):[t for t,label in zip(unique,labels) if label==c] for c in sorted(set(labels))}
        self.weights={c:np.array([counts[t] for t in values]) for c,values in self.references.items()}
        self.known=dict(zip(unique,map(int,labels)))
        self.representatives={c:matrix.medoid([t for t in values for _ in range(counts[t])]) for c,values in self.references.items()}
    def category(self,text):
        if text in self.known:return self.known[text]
        if text not in self.matrix.index:raise ValueError('Evaluation reason absent from precomputed matrix')
        scores={c:float(np.average(self.matrix.block([text],refs)[0],weights=self.weights[c])) for c,refs in self.references.items()}
        return max(scores,key=scores.get)
