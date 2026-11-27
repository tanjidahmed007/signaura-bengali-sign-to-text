# Dataset label-order verification

The supplied metrics and pickle artifact expose only numeric class labels `0`–`37`. The Kaggle dataset page confirms that the source has 38 BdSL alphabet classes and directories named with numeric values, but it does not publish a numeric-directory-to-Bengali-letter ordering in the page metadata. The reviewed research sources describe the 38 consonant classes and show alphabet examples, but do not provide a verified mapping for the artifact's numeric class order. SignAura therefore displays the trained result as a numeric Bengali class code rather than guessing a Bengali letter or word.

Sources reviewed:

- https://www.kaggle.com/datasets/muntakimrafi/bengali-sign-language-dataset — source dataset page; confirms 38 classes and numeric directories.
- https://www.mdpi.com/2076-3417/12/8/3933 — overview of the 38 BdSL dataset and Bengali consonant coverage; no numeric class ordering.
- https://pmc.ncbi.nlm.nih.gov/articles/PMC10700577/ — Bengali sign dataset context and examples of Unicode-labelled folders in a different KU-BdSL dataset; not the supplied artifact's 0–37 ordering.
