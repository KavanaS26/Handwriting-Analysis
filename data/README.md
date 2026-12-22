# Data

No images are stored in this repository.

| Dataset | Where to get it | Licence | Used for |
|---|---|---|---|
| Potential Dysgraphia Handwriting Dataset of School-Age Children (Ramlan et al., 2023) | https://data.mendeley.com/datasets/39hr8dx76p/1 | CC BY 4.0 | Optional benchmark and transfer test |
| School handwriting dataset (our own: children aged 9-12, grades 3-5, same four sentences, photographed on three phones) | **Not public.** It contains children's handwriting collected under school permission and parental consent. | Private | Main experiments |

To run the notebook on your own data, create this layout (the file name, e.g. `A1`, is the child code and must be the same on every phone):

```
Dataset/
  PhoneName1/  No-... (group A)/  A1.jpg ...
               Moderate... (group B)/  B1.jpg ...
               Dys... (group D)/  D1.jpg ...
  PhoneName2/  (same children, same file names)
```
