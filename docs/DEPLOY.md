# Deploy CiteWell (Render, free) and use it from your phone

You deploy two things: the **API** (backend) and the **website** (frontend). Each gets its own link.
Total time: about 20 minutes, most of it waiting for the first build.

## 1. Put the code on GitHub

```bash
git init && git add . && git commit -m "CiteWell"
git remote add origin https://github.com/<you>/citewell.git && git push -u origin main
```
`backend/.env` is git-ignored, so your keys and passwords are not uploaded. Check that `git status` does not list it.

## 2. Google sign-in (one-time, free)

1. Open <https://console.cloud.google.com/> and create a project (or pick one).
2. **APIs & Services -> OAuth consent screen**: choose *External*, fill in the app name and your email, save.
   While the screen is in *Testing*, only emails you add under **Test users** can sign in. Click **Publish app**
   when you want anyone to be able to (the basic email/profile scopes need no verification).
3. **APIs & Services -> Credentials -> Create credentials -> OAuth client ID -> Web application**.
4. Under **Authorized JavaScript origins** add `http://localhost:5173` now, and your website's Render URL later
   (step 4). No redirect URI is needed.
5. Copy the **Client ID**. It looks like `1234-abc.apps.googleusercontent.com`. It is not a secret.

## 3. Create the services on Render

1. Render dashboard -> **New -> Blueprint** -> choose your repo. Render reads `render.yaml` and proposes two services:
   `citewell-api` and `citewell`.
2. Fill in the values it asks for:

   | Where | Name | Value |
   |---|---|---|
   | citewell-api | `ADMIN_EMAIL` | your admin email |
   | citewell-api | `ADMIN_PASSWORD` | a long, unique password (see the note below) |
   | citewell-api | `GROQ_API_KEY` | free key from <https://console.groq.com/keys> |
   | citewell-api | `GOOGLE_CLIENT_ID` | the Client ID from step 2 |
   | citewell-api | `FRONTEND_ORIGINS` | put `https://placeholder.example` for now |
   | citewell | `CITEWELL_API` | put `https://placeholder.example` for now |

   `JWT_SECRET` is generated for you.
3. Click **Apply**. The first API build takes several minutes (it downloads the search model and builds the sample index).

## 4. Connect the two (two copy-pastes)

1. When `citewell-api` is live, open its page and copy its URL, e.g. `https://citewell-api-abcd.onrender.com`.
   Visit `<that URL>/health`: you should see `{"status":"ok","ready":true,...}`.
2. In the **citewell** (website) service -> Environment -> set `CITEWELL_API` to that URL -> **Manual deploy**.
3. Copy the website's URL, e.g. `https://citewell.onrender.com`.
4. In **citewell-api** -> Environment -> set `FRONTEND_ORIGINS` to the website URL (no trailing slash) -> it redeploys.
5. In Google Cloud (step 2.4) add the website URL to **Authorized JavaScript origins**.

Open the website link. You should see the login page with the Google button.

## 5. Use it on your phone and laptop

Just open the website link on any device.

* **Laptop (Chrome/Edge)**: click the install icon at the right end of the address bar.
* **Android / Chrome**: tap **Install app** in the menu (the app's sidebar also shows an **Install app** entry).
* **iPhone / Safari**: Share -> **Add to Home Screen** (the sidebar shows a reminder).

It then opens full screen like a normal app, with its own icon. The sidebar's **Manifest** link gives you
the `manifest.webmanifest` (the file that makes it installable).

## Things to know about the free plan

* **Sleeping**: an idle free service sleeps; the first visit then takes up to a minute. The page shows a
  "waking the server" message and retries by itself.
* **Memory**: the API fits in 512 MB because it uses ONNX embeddings (no PyTorch). Keep uploads small (defaults: 3 files, 15 MB).
* **Data**: users and feedback live in a SQLite file that a free instance loses on restart. To keep it, use a paid plan, add a
  disk (the commented lines in `render.yaml`) and set `DATABASE_PATH=storage/data/citewell.db`.
* **Admin password**: the login page is public and the admin panel lists users' emails and feedback. A short password such as
  one you use locally is fine on your laptop, but use a long unique one on the public server. Change it any time by editing
  `ADMIN_PASSWORD` and redeploying.

## Troubleshooting

| Symptom | Fix |
|---|---|
| Browser console says "blocked by CORS" | `FRONTEND_ORIGINS` must equal the website URL exactly (https, no trailing slash). |
| Google button missing | `GOOGLE_CLIENT_ID` not set on the API, or the website URL is not in Authorized JavaScript origins. |
| "This Google sign-in was issued for a different app" | The Client ID on the API differs from the one the page uses. Set it once, on the API only. |
| Google says access blocked | OAuth consent screen is in *Testing*: add your email as a test user, or publish the app. |
| Page stuck on "Warming up the search model" | Open `<api>/health`. If `state` is `error`, check the API logs on Render. |
| "no language-model key configured" | Set `GROQ_API_KEY` on the API, or paste your own key in the app's Settings. |
| Website still shows an old API URL | Redeploy the website after changing `CITEWELL_API` (it is written into `config.js` at build time). |
