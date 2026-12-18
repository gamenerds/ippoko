# Third-party notices

Ippoko is MIT licensed (see `LICENSE`). It includes work from the projects below under their own licenses.

## Dexter (Steelman Labs)

- Source: https://github.com/Steelman-Labs/dexter
- License: Apache License 2.0, https://www.apache.org/licenses/LICENSE-2.0
- Model: Dexter-1 0.8B (`SteelmanLabs/Dexter-1-0.8B` on Hugging Face), also Apache License 2.0. Ippoko downloads the weights at run time and does not ship them.

`src/ippoko/pointer/model/` is a port of Dexter's model runner (`server/src/dexter_mlx`, `server/src/dexter_model`, `server/src/dexter_server`).
`src/ippoko/pointer/model/dexter_mlx/` is Dexter's MLX backbone, vendored with these changes: relative imports, numpy in place of torch for the
vision position tables, and the patch embedding's input cast read from the position embedding so the Linear layers can be quantized.
The rest of `src/ippoko/pointer/model/` rewrites Dexter's torch code in numpy. Each file derived from Dexter names its upstream file in its first line.

`tests/fixtures/pointer/fire_*.npz` are Dexter's parity fixtures (`server/tests/fixtures/parity`), and `tests/fixtures/pointer/model/` holds
configuration files from the Dexter-1 0.8B checkpoint, both unmodified.

Licensed under the Apache License, Version 2.0 (the "License"); you may not use these files except in compliance with the License.
You may obtain a copy of the License at

    http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied. See the License for the specific language governing permissions and
limitations under the License.

## Benson (Kenvero)

- Source: https://github.com/kenveroworks/benson
- License: MIT License

These files in `native/Sources/IppokoApp/` include code adapted from Benson's `Sources/Jarvis/Hands/`, and `Sources/Jarvis/Security/` where noted:

- `PrivacyShield.swift`, and the same list of apps in `src/ippoko/pointer/mac.py`, from `AccessibilityEngine.swift` (`PrivacyAppPolicy`).
- `ScreenReader.swift`, from `AccessibilityEngine.swift`: what is on top read first, the toolbar limit, the press checks, and Save and Open panels.
- `MacActions.swift`, from `InputInjector.swift`: line breaks in chat apps, and pasting that puts the clipboard back.
- `BrowserTabs.swift`, from `SystemToolsEngine.swift`: finding and reusing an open browser tab.
- `MacMenuBar.swift`, from `AccessibilityEngine.swift`: reading the menu bar and using its commands.
- `ScreenVision.swift`, from `ScreenVisionEngine.swift` and `Security/PrivacyRedactor.swift`: finding text in a picture of the screen, and telling when
  the screen holds still.

MIT License

Copyright (c) 2026 Kenvero

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
