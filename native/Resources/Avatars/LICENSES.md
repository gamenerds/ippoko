# Avatar licenses

## Model sources

All the models are built from sample models that pixiv Inc. (VRoid Project) has released under CC0. The legal text is in [licenses/CC0-1.0.txt](licenses/CC0-1.0.txt). Attribution is not required.

| File | Made from | pixiv's license page (read 2026-12-02) |
|---|---|---|
| `shino/school.vrm` | Sendagaya Shino | [Sendagaya Shino](https://vroid.pixiv.help/hc/en-us/articles/360013482714-Sendagaya-Shino) |
| `shino/coat.vrm` | Face, hair and skeleton of Sendagaya Shino; body and clothes of β Ver AvatarSample_1 (Sendagaya Shibu), Darkness version | [β Ver AvatarSample_1](https://vroid.pixiv.help/hc/en-us/articles/360012381793), which shows the Darkness version ("The left side is the Darkness version") |
| `shino/apron.vrm` | Face, hair and skeleton of Sendagaya Shino; body and clothes of Vivi (β Ver AvatarSample_2) | [β Ver AvatarSample_2](https://vroid.pixiv.help/hc/en-us/articles/360014900273) |
| `shino/hoodie.vrm`, `shino/track.vrm`, `shino/stage.vrm` | Ippoko's own designs. Face, hair and skeleton of Sendagaya Shino; body and dress cut of Vivi; fabric folds, skin and shoe textures of HairSample_Female. The stage jacket's bow is Shino's school bow, recoloured | The two pages above, and pixiv's [list of CC0 sample models](https://vroid.pixiv.help/hc/en-us/articles/4402614652569-Do-VRoid-Studio-s-sample-models-come-with-conditions-of-use), which names HairSample_Female |
| `darkness/coat.vrm` | β Ver AvatarSample_1 (Sendagaya Shibu), Darkness version: silver hair, red eyes, pointed ears | [β Ver AvatarSample_1](https://vroid.pixiv.help/hc/en-us/articles/360012381793), and pixiv's [list of CC0 sample models](https://vroid.pixiv.help/hc/en-us/articles/4402614652569-Do-VRoid-Studio-s-sample-models-come-with-conditions-of-use), which pictures this version |
| `vita/cyber.vrm` | Vita (β Ver AvatarSample_3) | [β Ver AvatarSample_3](https://vroid.pixiv.help/hc/en-us/articles/360014900113) |
| `victoria/dress.vrm` | Victoria Rubin (β Ver AvatarSample_4) | [β Ver AvatarSample_4](https://vroid.pixiv.help/hc/en-us/articles/360014900233) |
| `fumiriya/school.vrm` | Sakurada Fumiriya | [Sakurada Fumiriya](https://vroid.pixiv.help/hc/en-us/articles/360014788554-Sakurada-Fumiriya) |
| `fumiriya/hoodie.vrm` | HairSample_Male, hair included, shown as Sakurada Fumiriya's White Hoodie | The list of CC0 sample models above, which names it |

Ippoko’s additions to the hoodie, track jacket and stage jacket use the [project’s BSD 3-Clause license](licenses/Ippoko.txt). Their VRM metadata links to that license. The underlying pixiv assets retain their CC0 dedication.

The model pages say:

> The CC license* for this model is CC0. This model can be edited and used freely. […] To the extent possible under law, pixiv Inc. has waived all copyright and related or neighboring rights to this model. This work is published from: Japan.

pixiv's newer AvatarSample_A to Z models are **not** CC0, so don't use them. They are different models from the β Ver AvatarSample_1 to 4, which some mirrors call AvatarSample_D to G.

Source files:

| Source | Download | SHA-256 |
|---|---|---|
| `Sendagaya_Shino.vrm` | [madjin/vrm-samples](https://github.com/madjin/vrm-samples/blob/HEAD/vroid/beta/Sendagaya_Shino.vrm) | `1e177c1a7b14f783a9c48395831db8616260d3bddd4154cb2784b779adca49b5` |
| `AvatarSample_D_Darkness.vrm` | [OpenGameArt: VRoid Studio CC0 models](https://opengameart.org/content/vroid-studio-cc0-models) | `037951ea624ff5ab8ef302e00abe74edfe823f381f009a8455f962e62357d42a` |
| `Vivi.vrm` | [madjin/vrm-samples](https://github.com/madjin/vrm-samples/blob/HEAD/vroid/beta/Vivi.vrm) | `eaf902e041a7a810f1423599ae75682f61184ab6ef0206da9a8ed9caa8ec3a9d` |
| `HairSample_Female.vrm` | [madjin/vrm-samples](https://github.com/madjin/vrm-samples/blob/HEAD/vroid/beta/HairSample_Female.vrm) | `adfd242317aaabc773f31f7fff7b013979fbb5baa47e97427a78913d9cb4e979` |
| `Vita.vrm` | [madjin/vrm-samples](https://github.com/madjin/vrm-samples/blob/HEAD/vroid/beta/Vita.vrm) | `f2bf78f28a24e2f75f5ca0b6c3b646654c394e4b03592dfaa0d0633ef0972b4d` |
| `Victoria_Rubin.vrm` | [madjin/vrm-samples](https://github.com/madjin/vrm-samples/blob/HEAD/vroid/beta/Victoria_Rubin.vrm) | `b1372131bdbf233f46320146d565f342a7e4f6f4b8f2aefb301f1a283ec07e1e` |
| `Sakurada_Fumiriya.vrm` | [madjin/vrm-samples](https://github.com/madjin/vrm-samples/blob/HEAD/vroid/beta/Sakurada_Fumiriya.vrm) | `d8fb05f33e377df028cb6b9d58c441ce68326c41fa23f6c735d40c65ae3dc710` |
| `HairSample_Male.vrm` | [madjin/vrm-samples](https://github.com/madjin/vrm-samples/blob/HEAD/vroid/beta/HairSample_Male.vrm) | `7aeca142dabbc26ba0f5b9c998c8f3cb6df341287d67788427ac837223785a3f` |

All the originals carry `licenseName: CC0` in their metadata. Changes made here, besides the three designs: clothes moved onto Shino's skeleton and skin tone matched (Shino's outfits only), spring bone centres cleared, textures reduced, unused expressions and the thumbnail removed. See [`native/Avatar/README.md`](../../Avatar/README.md).

## Renderer: MIT

`renderer/avatar.js` bundles three.js and @pixiv/three-vrm, both MIT. See [licenses/renderer.txt](licenses/renderer.txt).
