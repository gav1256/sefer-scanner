# Sefer Scanner

An iPhone app for scanning sefarim and other books so they can be translated with
[Preserved-Translations](https://github.com/gav1256/Preserved-Translations).
Everything runs on the phone. There is no server and no account.

## What it does

- **Scan a whole book quickly.** Hold the phone over the open book. The camera
  takes each photo by itself once you turn the page and hold still (turn
  **Auto** off to use the shutter button). Apple's document camera, photos
  from your library and PDFs from Files can be added too.
- **Checks every photo straight away.** If a photo is blurry, a finger covers
  text, or glare washes out the print, the camera stops and asks you to retake
  it before you turn to the next page. Pages that may need a retake get a red
  mark in the book.
- **Turns it upright and crops to the book.** Sideways or upside-down photos
  are turned the right way, and the table around the book is cut away (drag
  the corners to adjust).
- **Splits two-page spreads** at the fold, using the gutter shadow and the
  blank band between the pages. In a Hebrew book the right-hand page comes
  first. You can move the fold or keep only one page.
- **Flattens curved pages.** Text lines that bend towards the binding are
  straightened, small tilts are fixed, and letters squeezed next to the spine
  are stretched back. The app checks that the lines really got straighter and
  leaves the page alone if they did not.
- **Cleans the page without losing anything.** Lighting is evened out, the
  gutter shadow and glare are removed, and the paper turns white. Nothing is
  turned into pure black-and-white, so handwritten notes in pen or pencil,
  pictures and coloured diagrams keep their look. Fingers holding the book
  down are painted out.
- **Two looks:** *Natural* (even lighting, otherwise as photographed) and
  *Fresh print* (pure white paper and crisp black text, so it looks newly
  printed; show-through from the other side of the paper disappears). Either
  can be grayscale.
- **Books with ordered pages.** Retake, reorder or delete photos. Every page
  is always re-made from the original photo, so any change can be undone.
- **Export** a PDF of the book (300 DPI) and every page as a full-resolution
  PNG, through the share sheet, AirDrop or the Files app.
- **Send to translator:** pick a folder once (for example in iCloud Drive or
  Google Drive). Each book is copied there as a folder that Preserved-Translations
  can use as it is.

## The book package (what "Export" and "Send to translator" make)

The app writes one folder per book and shares it as a `.zip` of that folder.
The desktop translator in Preserved-Translations unpacks it.

```
<slug>/
  book.json                 manifest (below)
  pages/<slug>_001.png ...  every page, in reading order, flattened and split, 300 DPI
  <slug>.pdf                optional: the same pages as one PDF
  HOW-TO-TRANSLATE.txt      the command-line way to run it
```

`<slug>` is the title in lowercase ASCII letters, digits and `_` (or
`book_YYYYMMDD_HHMM` for a Hebrew-only title). `book.json`:

```json
{
  "format": "sefer-book",
  "format_version": 1,
  "title": "Ohr HaChaim",
  "slug": "ohr_hachaim",
  "language": "he",
  "reading_direction": "rtl",
  "page_count": 2,
  "dpi": 300,
  "pages_are_single": true,
  "look": "natural",
  "grayscale": false,
  "made_by": "Sefer Scanner (iOS)",
  "exported": "2026-12-10T15:00:00Z",
  "pages": [
    {"page": 1, "file": "pages/ohr_hachaim_001.png"},
    {"page": 2, "file": "pages/ohr_hachaim_002.png"}
  ]
}
```

- `format_version` goes up only when a change would break a reader; new keys
  may be added at any time, and readers should ignore keys they do not know.
- `language` is the language of the book's text (`he`, `en`, or `unknown`).
  `reading_direction` is `rtl` or `ltr`.
- `pages` is the reading order. `file` is left out when PNG pages were not
  exported (then use the PDF, one book page per PDF page).
- `pages_are_single: true` means each image is one book page, already split
  from its spread: the translator should not split it again.
- `look` is `natural` or `freshPrint`.

The folder is also a Preserved-Translations work folder, so on the command line:

```
python -m preserved_translations run "<slug>/pages/"*.png -o "<slug>" --pdf "<slug>-translated.pdf"
```

## Free install without a Mac (Windows PC + free Apple ID)

No developer account needed. The app has to be re-installed every 7 days (a
free Apple ID's limit), which Sideloadly makes a two-click job.

**Once, on the Windows PC**

1. Install **iTunes** and **iCloud** from Apple's website, not the Microsoft
   Store versions: <https://www.apple.com/itunes/download/win64> and
   <https://support.apple.com/en-us/103232>. Sideloadly needs these to talk
   to the iPhone.
2. Install **Sideloadly** from <https://sideloadly.io>.

**Each time you install or update**

1. Download `SeferScanner.ipa` from the
   [latest-build release](https://github.com/gav1256/sefer-scanner/releases/tag/latest-build)
   (GitHub builds it automatically after every change).
2. Plug the iPhone into the PC with a cable, unlock it, and tap **Trust** if
   it asks.
3. Open Sideloadly. Drag `SeferScanner.ipa` onto the box at the top left.
   Choose your iPhone, type your Apple ID email, and click **Start**. Enter
   your Apple ID password (and the 6-digit code if asked). It is sent only to
   Apple.
4. **First time only, on the iPhone:**
   - **Settings > General > VPN & Device Management**: tap your Apple ID
     under *Developer App*, then **Trust**.
   - **Settings > Privacy & Security > Developer Mode**: turn it on and let
     the phone restart, then tap **Turn On** after the restart. (The option
     appears only after an app has been sideloaded.)
5. Open Sefer Scanner.

**Every 7 days** the app stops opening. Your books stay on the phone: plug in,
open Sideloadly, and click **Start** again with the same file (or a newer
one). In Sideloadly's advanced options you can turn on automatic refresh over
Wi-Fi while the PC is on.

**AltStore** (<https://altstore.io>) also works: install AltServer on the PC,
install AltStore on the iPhone through it, then in AltStore tap **+** and
choose the downloaded `SeferScanner.ipa`. AltStore refreshes the app by itself
over Wi-Fi when the PC is on.

The app needs no special Apple permissions (only the camera, photos and its
own files), so a free Apple ID can install everything in it.

## Getting the app onto your iPhone with TestFlight

You need:

1. **An Apple Developer Program membership** (US$99 a year). Sign up at
   <https://developer.apple.com/programs/enroll/> with your Apple Account.
   Approval can take a day or two.
2. **Either** this GitHub repository (no Mac needed, Option A below) **or** a
   Mac with Xcode, used once to switch on Xcode Cloud (Option B).

### Step 1: Register the app with Apple (in a web browser)

1. Pick a bundle ID, a name in reverse-domain style that nobody else uses, for
   example `com.yourname.seferscanner`.
2. Go to <https://developer.apple.com/account/resources/identifiers/list>,
   click **+**, choose **App IDs**, then **App**, and click **Continue**.
   Description: `Sefer Scanner`. Bundle ID: **Explicit**, and type your bundle
   ID. Click **Continue**, then **Register**.
3. Go to <https://appstoreconnect.apple.com/apps>, click **+**, then **New App**.
   Platform **iOS**. Name: `Sefer Scanner` (if the name is taken, add a word,
   such as `Sefer Scanner Gav`). Primary language: English. Bundle ID: choose
   the one you registered. SKU: `seferscanner`. Click **Create**.
4. Note your **Team ID**: it is on <https://developer.apple.com/account> under
   **Membership details** (10 letters and digits).

### Option A: Build and upload from GitHub (no Mac)

GitHub's Mac computers build the app and upload it to TestFlight when you
press a button.

1. **Make an App Store Connect API key.** In App Store Connect open
   **Users and Access**, then the **Integrations** tab, then
   **App Store Connect API**, and **Team Keys**. (The first time, click
   **Request Access** and accept.) Click **+**, name it `GitHub`, access
   **Admin**, and click **Generate**. Write down the **Issuer ID** (shown above
   the list) and the **Key ID**, then click **Download** to get the
   `AuthKey_XXXXXXXXXX.p8` file. You can download it only once, so keep it safe.
2. **Give GitHub the key.** On GitHub open this repository, then
   **Settings** > **Secrets and variables** > **Actions**.
   On the **Secrets** tab, click **New repository secret** four times:

   | Name | Value |
   |---|---|
   | `APPLE_TEAM_ID` | your Team ID |
   | `ASC_KEY_ID` | the Key ID |
   | `ASC_ISSUER_ID` | the Issuer ID |
   | `ASC_PRIVATE_KEY` | open the `.p8` file in Notepad and paste all of it, including the `BEGIN` and `END` lines |

   On the **Variables** tab, click **New repository variable**: name
   `BUNDLE_ID`, value your bundle ID.
3. **Build.** Open the **Actions** tab, click **TestFlight** on the left, then
   **Run workflow** > **Run workflow**. It takes about 10 to 20 minutes. A green
   tick means the app was uploaded. A red cross: click it to see which step
   failed; the "Check the settings" step names anything missing.
4. Go to **Install the app** below.

GitHub's Mac computers are free for public repositories. For a private
repository, GitHub's free plan includes a limited number of Mac minutes each
month (enough for several builds).

### Option B: Xcode Cloud (needs a Mac once)

Apple's own build service. The first setup has to be done in Xcode on a Mac
(borrowed is fine); after that it builds by itself whenever the code changes.

1. On the Mac, install Xcode from the App Store and open it. In
   **Xcode > Settings > Accounts**, add your Apple Account.
2. **File > Open**, and open this repository's `SeferScanner.xcodeproj`
   (clone it first with **Source Control > Clone…**, using this repository's
   URL).
3. Click the **SeferScanner** project in the left column, then the
   **SeferScanner** target, then **Signing & Capabilities**. Choose your
   **Team**, and change **Bundle Identifier** to your bundle ID. Commit and
   push this change (**Source Control > Commit…**, tick **Push to remote**).
4. **Product > Xcode Cloud > Create Workflow**. Choose the SeferScanner
   product, let Xcode Cloud connect to GitHub when it asks, and in the
   workflow, under **Actions**, add **Archive** for **iOS** with deployment
   preparation **TestFlight (Internal Testing Only)**. Click **Save**, then
   **Start Build**.
5. From then on the workflow runs on every change (you can also start it in
   App Store Connect under **Xcode Cloud**).

### Install the app

1. In App Store Connect open your app, then **TestFlight**. The uploaded build
   appears after Apple processes it (5 to 30 minutes). If it says **Missing
   Compliance**, click **Manage** and answer that it uses no non-exempt
   encryption (the app already declares this, so usually it is not asked).
2. Under **Internal Testing**, click **+** to make a group, and add yourself
   (your Apple Account must be a user of the team, which the account holder
   always is).
3. On the iPhone, install **TestFlight** from the App Store, sign in with the
   same Apple Account, and open the email invitation (or the TestFlight app):
   tap **Install**.
4. Later builds show up in TestFlight automatically. Each build lasts 90 days.

## For developers

- SwiftUI, iOS 17+, no third-party packages. Open `SeferScanner.xcodeproj`
  in Xcode 16 or newer.
- `SeferScanner/Processing/` holds the image work, in plain Swift on RGBA
  buffers plus Apple's Vision framework (text orientation, document edges,
  hand pose). `tools/reference_cleanup.py` is the same cleanup in Python, for
  trying changes on photos on a computer before porting them.
- The `Build` workflow compiles the app on every push.
- The bundle ID in the project is a placeholder (`com.example.seferscanner`);
  the TestFlight workflow replaces it with the `BUNDLE_ID` variable.
- Book photos are copyrighted: keep test photos out of this repository.
