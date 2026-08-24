# Architecture

```text
MovieLens 1M ratings + movies
            |
            v
Temporal per-user split: train | validation | locked test
            |
            v
Item-item collaborative scores + genre affinity + popularity fallback
            |
            +--> validation NDCG@10 selects policy
            |
            v
Refit on train + validation --> one locked-test report --> Streamlit demo
```

The application accepts temporary local film preferences. It does not save profiles or make claims about real user satisfaction.

