# Interview notes

## Pitches
**30 seconds:** I built a prototype that reads a prescription image with OpenCV and Tesseract, has the user
confirm the medicine, and ranks similar records using TF-IDF and cosine similarity, with SQLite and Streamlit.
It shows similarity, not medical equivalence.

**1 minute:** add: I cleaned about 11.8k records, built features from ingredients (weight 0.7) and uses (0.3),
grouped records with K-Means, and tolerated spelling errors with difflib. Uncertain text is never used
without confirmation.

**2 minutes:** add the pipeline order, why each choice was made (below), how it was evaluated, and limitations.

**End to end:** raw CSV -> remove exact duplicates and clean spacing -> parse ingredients -> SQLite ->
TF-IDF -> SVD -> K-Means. At run time: image -> grayscale, resize, CLAHE, Gaussian, median, Otsu, deskew ->
Tesseract with confidence -> name match -> confirmation -> cosine -> threshold, shared ingredient check,
remove duplicates -> top 5 -> history saved.

## Python, Pandas, NumPy
- **Context manager?** `connect()` commits or rolls back and always closes the connection.
- **classmethod?** `Recommender.load()` builds an object from saved files; tests use the normal constructor.
- **map vs vectorised code?** `map` calls a Python function per value; used for custom parsing.
- **drop_duplicates subset?** Only rows equal in all medical fields are removed.
- **explode?** Turns a list in one cell into one row per item (ingredient counts).
- **argsort?** Returns positions in sorted order; negate scores for highest first.

## OpenCV and OCR
- **Why grayscale?** Text needs brightness, not colour. OpenCV loads BGR.
- **Gaussian vs median?** Gaussian averages with weights; median removes speckles and keeps edges better.
- **Otsu?** Picks the threshold that best separates two brightness groups.
- **Deskew?** Try angles; level lines give the highest variance of row sums.
- **--psm 6?** Treat the page as one block of text.
- **Handwriting?** Tesseract is weak at it, so there is manual entry and confirmation.
- **CER and WER?** Edit distance divided by the true length, in characters or words.

## SQL and database
- **Why SQLite?** A single file, no server. MySQL suits many concurrent users. CSV has no keys or queries.
- **Primary and foreign key?** Unique row identity; a reference that must exist.
- **SQL injection?** `?` placeholders keep input as data.
- **JOIN vs LEFT JOIN?** LEFT JOIN keeps unmatched left rows.
- **WHERE vs HAVING?** WHERE filters rows; HAVING filters groups.
- **Weakness of the schema?** Ingredients are a delimited string; a normalised design has a linking table.

## TF-IDF and similarity
- **Feature vector?** A list of numbers describing one record.
- **TF-IDF?** Term count weighted up for rare terms: idf = ln((1+n)/(1+df)) + 1 in scikit-learn.
- **One token per ingredient?** So "clavulanic acid" is not split and "acid" does not match unrelated drugs.
- **Cosine?** Dot product divided by the lengths; 1 means same direction.
- **Why multiply blocks by square roots?** The final cosine becomes 0.7 x ingredient + 0.3 x uses.
- **Why not names?** Similar spelling says nothing about the drug.
- **Full matrix?** 11.8k squared is about 140 million values, so one row is computed on demand.
- **Score 1.0 means substitute?** No. Strength, form, release type and the patient still matter.

## K-Means and alternatives
- **Unsupervised?** No labels; the algorithm finds structure.
- **Steps?** Choose k centres, assign points, move each centre to its mean, repeat.
- **Centroid, inertia?** Cluster mean; sum of squared distances to centroids.
- **Elbow and silhouette?** Where inertia stops falling fast; how close points are to their own cluster vs the next.
- **Why SVD first?** Smaller dense vectors make clustering and metrics practical.
- **Hierarchical?** Merges clusters into a tree; no fixed k at the start but costly in memory. Not implemented.
- **DBSCAN?** Density based, finds noise, sensitive to eps. Not implemented.
- **Why K-Means?** Simple, fast, easy to explain.

## Recommendation, testing, metrics
- **Type of recommender?** Content based; there is no user behaviour data.
- **Why grouped split?** So an exact composition is not in both train and test.
- **Data leakage?** TF-IDF, SVD and K-Means are fitted on training data only during evaluation.
- **Why retrain on everything afterwards?** The app should cover all records.
- **Precision@K, Recall@K?** Relevant share of the top K; share of all relevant items found.
- **Biggest evaluation weakness?** Shared use is a proxy, not expert judgement.

## Complexity (n records, k clusters, d dimensions, i iterations)
- Query: proportional to non-zero features, plus O(n log n) sorting.
- K-Means: O(n k d i). Full similarity matrix: O(n^2) space.
- Name matching: compares against all names, the slowest part as data grows.

## Hard cross-questions and scenarios
- **Unknown brand?** Say it is unknown; recommend nothing.
- **OCR reads a wrong but real name?** The user must confirm composition against the prescription.
- **1 million medicines?** Indexed search for names, approximate nearest neighbours for vectors.
- **Is the model accurate?** Quote only your measured proxy metrics and say what they mean.
