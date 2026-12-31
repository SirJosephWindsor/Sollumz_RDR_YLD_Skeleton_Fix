<p align="center">
  <img src="https://staticdelivery.nexusmods.com/mods/3024/images/9845/9845-1791583487-1853402975.png" alt="Sir Joseph's Ultimate Sollumz RDR">
</p>

<h1 align="center">Sir Joseph's Ultimate Sollumz RDR</h1>

<p align="center">
  <b>A Blender add-on for RDR2 modding.</b><br>
  Pull clothing, props and vehicles straight out of your game, dress up your ped, edit YLD cloth,<br>
  shape faces, play and make animations, build guns and export it all back.
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Blender-4.2%20to%205.2-ea7600?style=for-the-badge&logo=blender&logoColor=white" alt="Blender 4.2 to 5.2">
  <img src="https://img.shields.io/badge/Red%20Dead%20Redemption-2-8b0000?style=for-the-badge" alt="Red Dead Redemption 2">
  <img src="https://img.shields.io/badge/License-GPLv3-blue?style=for-the-badge" alt="GPLv3">
</p>

<p align="center">
  <a href="https://github.com/SirJosephWindsor/Ultimate_Sollumz_RDR_YLD_Skeleton_Fix/releases"><img src="https://img.shields.io/github/downloads/SirJosephWindsor/Ultimate_Sollumz_RDR_YLD_Skeleton_Fix/total?style=for-the-badge&label=Downloads&color=2ea043" alt="Downloads"></a>
</p>

<p align="center">
  <a href="https://github.com/SirJosephWindsor/Ultimate_Sollumz_RDR_YLD_Skeleton_Fix/releases/latest"><b>⬇ Download</b></a> ·
  <a href="#install"><b>Install</b></a> ·
  <a href="#updates"><b>Updates</b></a> ·
  <a href="#features"><b>Features</b></a> ·
  <a href="https://www.nexusmods.com/reddeadredemption2/mods/9845"><b>Nexus Mods</b></a>
</p>

> [!NOTE]
> This is an **experimental** fork, actively in development.

> [!TIP]
> **New in 1.20:** [Body Shape Weights](#faces-bodies-and-hats), [strap and rope cloth](#cloth-physics-yld), wind in the Movement Preview, [Showcase Render](#showcase-and-weather) and a [wear and weather preview](#showcase-and-weather).

![Sir Joseph next to the Fork Options panel](.github/images/fork-options.jpg)

Everything new lives in one place. Press **N** in the 3D view, open **Sollumz Tools** and look for **Sir Joseph's Fork Options**. RDR2 is the default game.

## Features

| | |
|---|---|
| [**Import from your game**](#import-from-your-game) | Type a name or browse pictures, get the model with its textures |
| [**Asset Browser**](#asset-browser) | Drag game and mod models into any scene |
| [**Map editor**](#map-editor) | Move, add and remove objects in the game's maps |
| [**Make clothing**](#make-clothing) | A wizard, a clipping finder, hats and seams |
| [**Cloth physics**](#cloth-physics-yld) | Fit, preview, edit or transfer YLD cloth, straps and ropes |
| [**Faces, bodies and hats**](#faces-bodies-and-hats) | Live expression sliders, YMT friendly, body shape weights |
| [**Showcase and weather**](#showcase-and-weather) | Pictures for your mod page, wet, mud, blood and snow |
| [**Animations**](#animations) | Play, create and retarget YCD animations |
| [**Skeletons and gun positions**](#skeletons-and-gun-positions) | Move holsters, edit `meta_base` skeletons |
| [**Guns**](#guns) | Swap parts or put your own gun in |
| [**World and export**](#world-and-export) | Navmeshes, YTYP, fragments and an export check |

### Import from your game

![Import From Game](.github/images/import-from-game.jpg)

- **Import From Game:** type a name and bring in clothing, props and vehicles from the game or from your installed mods, textures included. No exporting by hand.
- **Browse with pictures:** pick a kind (chairs, barrels, hats, coats and more) and see what each result looks like before you import it.
- **Open game files directly:** `.ydr`, `.yft`, `.ydd`, `.ybn`, `.ymap` and `.ynv`, with **File > Import** or by dragging them into Blender.
- **Outfit Loader:** load a whole outfit from a YMT onto one skeleton, with its textures and tints.
- **Automatic textures, cloth and skeletons:** missing textures (high resolution first), the matching `.yld` and the right `meta_base` skeleton are found for you.
- **Texture buttons:** Refresh Textures, Clear Texture Cache, Pack Textures Into .blend, and an option to use your own modded textures.
- **Looks closer to the game:** better skin, hair, beards, leather, metal and micro-detail, plus better previews for props and terrain.
- **Tint preview:** see tintable textures in the colours the game gives them. Preview only, your files are not changed.

### Asset Browser

![Asset Browser](.github/images/asset-browser.jpg)

- **Your own library:** add models from the game or your mods to Blender's Asset Browser, with their pictures.
- **Drag and drop:** pull them into any scene, as often as you like.

### Map editor

![A game map opened in Blender](.github/images/map-editor.jpg)

- **Open a game map:** find a `.ymap` by name and load it with its models.
- **Edit it like any scene:** move, turn, scale, copy and delete objects, or add new ones at the 3D cursor.
- **Save and build:** what you did not touch stays as it was, and the game `.ymap` is built for you.

### Make clothing

![Clipping Finder](.github/images/make-clothing.jpg)

- **Clothing Wizard:** pick a game item and put your mesh in. It takes the item's weights, shaders (with your textures), vertex colours and detail levels. Then add cloth, join seams, check and export from the same panel.
- **Clipping Finder:** click one item and everything poking through it is marked in red, with buttons to lift one side out or tuck the other in.
- **Wear It Like In Game:** hats sit at their own height, hair presses flat under them, coats and belts fit like in game.
- **Hat Flattening:** add it to haircuts that don't have it, and preview how hats press the hair down.
- **Transfer Weights and Seam Fixer:** give one item the skinning of another, and make heads, hands and bodies meet without a seam.
- **Bone mapping when you join geometry:** added a hair strand or merged an accessory? The bone table is updated for you.

### Cloth physics (YLD)

![Cloth editing](.github/images/cloth.jpg)

- **Fit Cloth From The Game:** one button gives your item the cloth of the game item shaped most like it, fitted to its length. It works on items that never had cloth.
- **Movement Preview:** watch the cloth move while the character walks, runs, turns around or stands in the wind, or plays any animation. You choose the wind's strength, direction and gusts. It is a close likeness, not the game itself.
- **Straps and ropes:** **Make Strap Or Rope Cloth** lays a narrow simulation down a hanging part, such as a tie, a tassel, a cord or the loose end of a rope.
- **Tear check:** finds where the mesh would split, before you start the game.
- **Full YLD import:** single drawables and multi-drawable merges, with the right `.yld` found automatically.
- **Edit it in Blender:** the physics grid, the visible mesh, or both together. Pin and unpin points, change point values and edit the collision capsules.
- **Make new cloth:** paint an area and build a simulation under it, transfer the cloth of a similar item, or use a completely new proxy mesh.
- **Choose the bones it follows:** see and change which bones drive the simulation grid.
- **Holds its shape in game:** springs are rescaled on export so edited cloth doesn't snap back.
- **Keeps your edits:** reweight, reshape or add geometry to coats, ponchos, chaps and hats; the cloth parts are re-attached on export.

### Faces, bodies and hats

![Expression sliders](.github/images/expressions.jpg)

- **Expression sliders:** face, body and hat sliders that change the model live.
- **YMT friendly:** load the values from a YMT, flip through its variations, undo, redo or go back to what the YMT had.
- **Take them with you:** copy or save your values as a ready-to-paste `<expressions>` block.
- **Body Shape Weights:** clothes that ignore the body sliders, such as cutscene or ported items, get the weights to follow them, from one button.

![Body sliders before and after Add Body Shape Weights](.github/images/body-shape.jpg)

### Showcase and weather

![Showcase Render](.github/images/showcase.jpg)

- **Showcase Render:** front, three quarter, side and back pictures of everything shown, a sheet of them, and an optional close-up and turning video. Your scene is left as it was.

![Wet, mud, blood and snow](.github/images/wear.jpg)

- **Wear & Weather:** see your clothing wet, muddy, bloody or snowed on, using the game's dirt and snow textures. A preview only: nothing is exported.

### Animations

![Animation Player](.github/images/animations.jpg)

- **Animation Player:** search the game's animations and play them on your ped, faces included. Open your own or a mod's `.ycd` too.
- **Make your own:** create new animations or edit the game's, and export a game-ready `.ycd` directly.
- **Retarget:** copy Mixamo, GTA V, Rigify or other RDR2 animations onto any RDR2 ped.
- **Props:** show what the ped holds during a clip, such as a bottle or a broom.
- **Weapon placements:** see where revolvers, long arms, bows, knives, lanterns and satchels sit on the body.

### Skeletons and gun positions

![Skeleton and Gun Positions](.github/images/skeleton.jpg)

- **Gun positions:** see where revolvers, long arms, bows, knives, lanterns and satchels sit on your ped, drag or type them into place, and mirror them to the other side.
- **Skeleton editor:** load any of the game's `meta_base` skeletons or your own `.yft.xml`, no drawable needed. Add bones or copy missing ones from another skeleton, then save.

### Guns

![Gun parts](.github/images/guns.jpg)

- **Swap parts:** try grips, stocks, sights, magazines, wraps and scopes with one click, each sitting on the gun's own bones.
- **Put your own gun in:** your mesh takes the game gun's name, bones, collision and shaders, and loose pieces are rigged by position.
- **Weapon materials:** wood, metal and tints show properly in Blender.

### World and export

- **Navmeshes (YNV):** import, edit, add special links, export and build the game `.ynv`.
- **YTYP:** props and interiors import and export without losing data.
- **Fragments (YFT):** export props with physics, and your skeleton edits are written to the file.
- **Export Check:** finds what would break in game before you export, with Fix buttons for the easy ones. It can also compare triangle counts and texture sizes with the game's own items.
- **Safer exports:** export stops if two items would be written to the same file, and **Only Selected Items** sits in the fork's export settings.
- **Build Game Files:** an export option that also writes the `.ydd`, `.ydr`, `.yft`, `.yld` and `.ybn` next to the XML.
- **Nothing gets lost:** per-drawable and extra skeletons survive merged imports and exports, render flags are written correctly, and shader settings export the way the file had them.

## Requirements

- [Blender](https://download.blender.org/release/) 4.2 to 5.2
- Optional: **CodeX** (tested with CodeX 29) or **OpenRDR2**. They are needed for everything that reads your game files (import from game, automatic textures and cloth, game animations) and for writing game-ready files. Without them, XML import and export work as usual.

## Install

1. Download the `.zip` from the [latest release](https://github.com/SirJosephWindsor/Ultimate_Sollumz_RDR_YLD_Skeleton_Fix/releases/latest). Don't unpack it.
2. In Blender: **Edit → Preferences → Get Extensions**.
3. Click the **⌄** menu at the top right, then **Install from Disk**.
4. Choose the `.zip`, then **restart Blender**.

This replaces an existing Sollumz RDR (Development) install that was made the same way, and your settings are kept. If you installed it any other way, remove that one first so the two don't clash.

## Updates

The add-on updates itself from this page, one click and your settings are kept.

1. In the 3D viewport press **N**, open the **Sollumz Tools** tab, then **Sir Joseph's Fork Options**.
2. Click **Check for Updates**.
3. If there is a newer version, click **Update to …**, then restart Blender.

Blender's **Allow Online Access** has to be on (**Edit → Preferences → System → Network**).

The button came with 1.18. On an older version, install the latest zip by hand once.

On Blender 4.4, if the button says a certificate has expired, install the latest zip by hand once. 1.19 fixes this.

## Credits

- The [Sollumz](https://github.com/Sollumz/Sollumz) team (Skylumz, Colton Fox, alexguirre and contributors) and the [Sollumz RDR](https://github.com/Sollumz/Sollumz_RDR) project this fork is built on. Head over there if you want to help the original.
- Special thanks to [M1rage0fSp1ders](https://www.nexusmods.com/profile/M1rage0fSp1ders)!

## License

This is a modified version of Sollumz, released under the [GNU General Public License v3](./LICENSE) or later.
Original copyright © 2020-2025 Skylumz, Colton and alexguirre. It comes without any warranty.

Red Dead Redemption 2 belongs to Rockstar Games. This project is not made or endorsed by them.
