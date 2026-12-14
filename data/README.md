# BookEra Data

`books.csv` consists of 180 novels, each labeled with one of four literary movements:
romanticism, realism, naturalism or modernism.
The book texts are not stored in this set. The notebook downloads them from Project Gutenberg using the IDs in the file.

## Contents
- 146 novels written in English, by 90 authors, published between 1764 and 1929
- 34 novels read in English translation
  They are used for training only.

### The structure of collected data

| | Romanticism | Realism | Naturalism | Modernism | Total |
| --- | --- | --- | --- | --- | --- |
| Training, English | 30 | 36 | 21 | 29 | 116 |
| Training, translated | 12 | 11 | 6 | 5 | 34 |
| Test, English | 7 | 9 | 6 | 8 | 30 |

The test set consists of books are by 26 authors who are not part of the training books.

## Columns
- `split`: `train` or `test`
- `label`: the literary movement
- `title`, `author`, `pub_year`: the book and its first publication year
- `translated`: `yes` for a translation, `no` for an English original
- `original_language`, `translator`: for translated books
- `reference`, `reference_url`: the source the label comes from
- `gutenberg_id`: the Project Gutenberg ID. A book split into volumes has several IDs separated by `;`.

## How the books were labeled
- Every label comes from a literary-history source, such as Encyclopaedia Britannica or a scholarly book or article.
- A book is kept when a source places it, or its author, in the movement.
- A book is left out when a credible sources do not agree to which movement the book belongs to. 
- Every Gutenberg ID was checked against the Gutenberg catalog, and only complete texts were used.