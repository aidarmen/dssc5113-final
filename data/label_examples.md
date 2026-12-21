# Labeled examples

Each class is labeled by the folder I put the photo in when I copied it from my phone. Three test photos per
class: floor in daylight, wood table, white kitchen table.

| Label | Examples |
|---|---|
| `ukulele` | [IMG_6815](../data/test_phone/ukulele/ukulele_001.jpg), [IMG_7096](../data/test_phone/ukulele/ukulele_017.jpg), [IMG_7187](../data/test_phone/ukulele/ukulele_032.jpg) |
| `violin` | [IMG_6842](../data/test_phone/violin/violin_001.jpg), [IMG_7082](../data/test_phone/violin/violin_018.jpg), [IMG_7179](../data/test_phone/violin/violin_034.jpg) |
| `kettle` | [IMG_6790](../data/test_phone/kettle/kettle_001.jpg), [IMG_7070](../data/test_phone/kettle/kettle_017.jpg), [IMG_7225](../data/test_phone/kettle/kettle_033.jpg) |
| `mug` | [IMG_6761](../data/test_phone/mug/mug_001.jpg), [IMG_7056](../data/test_phone/mug/mug_023.jpg), [IMG_7171](../data/test_phone/mug/mug_034.jpg) |
| `extension_cord` | [IMG_6998](../data/test_phone/extension_cord/extension_cord_001.jpg), [IMG_7158](../data/test_phone/extension_cord/extension_cord_019.jpg), [IMG_7215](../data/test_phone/extension_cord/extension_cord_037.jpg) |
| `headphones` | [IMG_6871](../data/test_phone/headphones/headphones_001.jpg), [IMG_7147](../data/test_phone/headphones/headphones_021.jpg), [IMG_7239](../data/test_phone/headphones/headphones_040.jpg) |
| `spoon` | [IMG_6965](../data/test_phone/spoon/spoon_001.jpg), [IMG_7113](../data/test_phone/spoon/spoon_017.jpg), [IMG_7204](../data/test_phone/spoon/spoon_032.jpg) |
| `fork` | [IMG_6919](../data/test_phone/fork/fork_001.jpg), [IMG_7129](../data/test_phone/fork/fork_016.jpg), [IMG_7197](../data/test_phone/fork/fork_031.jpg) |

## Labeling rules

- One image gets exactly one label: the class of the main object, the one that is largest and in focus.
- An image is labeled only if a person can name the class from the image alone, without context.
- Ambiguous cases:
  - two objects of different classes at a similar size (for example a fork and a spoon side by side): excluded;
  - a spoon standing in a mug: labeled `mug` if the mug is the main object, otherwise excluded;
  - teapot, samovar, coffee pot: not a kettle, excluded;
  - cup without a handle, glass, bowl: not a mug, excluded;
  - a mug whose handle is hidden only by the angle (it has one): labeled `mug`. This is the one place where I use
    what I know about the object, not only the image (one test photo, mug_006; written down after the evaluation,
    the label was not changed);
  - phone charger or a single plug without sockets: not an extension cord, excluded;
  - in-ear earbuds: not headphones, excluded;
  - ladle, serving spoon, spatula: not a spoon, excluded;
  - serving fork, pitchfork, carving fork: not a fork, excluded;
  - guitar, banjo-ukulele, guitalele: not a ukulele, excluded;
  - cello, double bass: not a violin, excluded;
  - drawings, diagrams, icons, adverts and photos where a person is the main subject: excluded.

## Hard but still labeled

- [IMG_7056](../data/test_phone/mug/mug_023.jpg): `mug` held in my hand, only part of the handle shows.
- [IMG_7073](../data/test_phone/kettle/kettle_020.jpg): `kettle` in dim light on a dark table.
- [IMG_7225](../data/test_phone/kettle/kettle_033.jpg): `kettle` with the reflection of me blurred; still clearly a kettle.
- [IMG_6784](../data/test_phone/mug/mug_006.jpg): `mug` seen from the side with the handle hidden behind it; kept because it is
  the same mug and it has a handle. This breaks the "from the image alone" rule; the rules above list it as the one
  exception (written down after the evaluation; the label was not changed).

## Excluded (ambiguous under the rules above)

- A clear glass cup without a handle: not a mug, never photographed for the test set.
- 185 near-copy floor shots (same object, same spot, only rotated): kept on my phone, left out of the test set.
- Web images: removed files and the reason for each are listed in `web_removed.csv`.
