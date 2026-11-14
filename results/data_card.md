# Data card

Source: Hugging Face `ashraq/fashion-product-images-small` (garments only: masterCategory Apparel).

| Step | Count |
|---|---|
| Raw rows | 44,072 |
| Garment rows | 21,361 |
| Unreadable or tiny images dropped | 0 |
| Exact duplicates removed | 733 (42 with conflicting labels) |
| Near-duplicate candidate pairs (256-bit dHash) / confirmed by pixels | 37,871,723 / 33,588 |
| Near-duplicate groups (kept within one split) | 642 groups, 1,689 images (largest 22) |
| Oversized look-alike chains dissolved | 8 |
| Near-duplicate groups with conflicting labels (suspected label noise) | 381 |
| Groups spanning two splits (leakage) | 0 |
| Final images | 20,628 (train 14,449, val 3,092, test 3,087) |

**articleType**: 15 classes kept (Bra, Briefs, Dresses, Jackets, Jeans, Kurtas, Sarees, Shirts, Shorts, Sweaters, Sweatshirts, Tops, Track Pants, Trousers, Tshirts); 2,411 rows with rarer classes and 0 rows without a label are excluded for this attribute only.

**baseColour**: 12 classes kept (Beige, Black, Blue, Brown, Green, Grey, Navy Blue, Pink, Purple, Red, White, Yellow); 2,562 rows with rarer classes and 0 rows without a label are excluded for this attribute only.

**usage**: 4 classes kept (Casual, Ethnic, Formal, Sports); 44 rows with rarer classes and 0 rows without a label are excluded for this attribute only.
