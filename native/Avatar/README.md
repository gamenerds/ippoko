# Avatar

The avatar is a VRM character drawn by [three-vrm](https://github.com/pixiv/three-vrm) in a transparent, click-through `WKWebView` above the status orb. Everything it needs is in `native/Resources/Avatars/`, and the page's content security policy blocks network access.

| Path | What it is |
|---|---|
| `Resources/Avatars/catalog.json` | Characters, and the outfits each one owns |
| `Resources/Avatars/<character>/` | One finished VRM and one preview image per outfit |
| `Resources/Avatars/renderer/` | The page, with `avatar.js` built from `Avatar/renderer/src/` |
| `Avatar/renderer/src/performer.js` | Poses, blinking, nodding and lips, independent of the loaded outfit |
| `Avatar/tools/build_outfit.py` | Puts a CC0 VRoid sample's clothes on a character |
| `Avatar/tools/design_outfit.py` | Ippoko's own outfits (hoodie, track jacket, stage jacket), painted and modelled over a sample dress |

## Add an outfit or a character

1. Get a VRM 0.x or 1.0 file you may redistribute and put it in `Resources/Avatars/<character>/`. To reuse clothes from a VRoid sample model, build it:

   ```bash
   uv run python native/Avatar/tools/build_outfit.py Sendagaya_Shino.vrm native/Resources/Avatars/shino/coat.vrm \
     --title "Shino (Tailored Coat)" --outfit AvatarSample_D_Darkness.vrm
   ```

   Without `--outfit` the character keeps its own clothes and the file is only slimmed down. That is how `shino/school.vrm` and every character other than Shino are made. One outfit per character is enough.

   To design new clothes, add a function to `design_outfit.py`. It paints the dress by position on the body and adds parts such as collars, cords and buttons:

   ```bash
   uv run python native/Avatar/tools/design_outfit.py hoodie Sendagaya_Shino.vrm native/Resources/Avatars/shino/hoodie.vrm \
     --title "Shino (Cozy Hoodie)" --dress Vivi.vrm --fabric HairSample_Female.vrm
   ```
2. Add it to `catalog.json`. `framing` is how many metres to show above and below the head bone, and it belongs to the character, so the face stays put when the outfit changes.
3. Put any image at the `preview` path, then render the check below and replace it with `closeup-<character>-<outfit>-in_conversation.png`.
4. Record the source and license in `Resources/Avatars/LICENSES.md`.

## Check it

```bash
cd native && swift build
.build/debug/IppokoApp --render-avatar /tmp/ippoko-avatar
```

This briefly shows the real panel, saves what the screen shows for every outfit and activity, and fails if an outfit doesn't load, the face moves between outfits, the character doesn't nod while hearing you, or the mouth moves without speech. Saving panel images needs the Screen Recording permission for your terminal. It leaves the running app and its settings alone.

## Change the renderer

```bash
cd native/Avatar/renderer && npm ci --ignore-scripts && npm run build
```

Commit the rebuilt `Resources/Avatars/renderer/avatar.js`. Building the app itself doesn't need Node.
