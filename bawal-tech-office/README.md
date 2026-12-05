# Bawal Tech Office

Daily office task manager for **Bawal Tech Media**, in the brand's yellow, black and white style.

Open `index.html` in any browser. You don't need to install or build anything.

## Features
- **Dashboard**: greeting, a Start/End Day work log with hours worked, today's stats, today's tasks with checkboxes, a progress ring, upcoming content, quick links to AI tools, a focus timer (25/50/5 min) and a quick note box.
- **Tasks Board**: To Do / In Progress / Done columns with drag and drop, categories (Content Creation, Video Editing, AI Tool Guides…), priority levels, due dates, search and filters.
- **Content Planner**: a weekly calendar for Reels, Shorts, YouTube videos, posts and stories, with a status for each (idea → scripting → shooting → editing → scheduled → published).
- **Notes**: colourful sticky notes for ideas and reminders.
- Light and dark themes, and a mobile-friendly layout.

All data is saved in your browser's localStorage, on your device only.

## Install as an app (with the Bawal Tech icon)
The app includes a web app manifest, icons and an offline service worker, so you can install it like a normal app.

1. Host it on GitHub Pages: open the repo's **Settings → Pages**, set **Source** to *Deploy from a branch*, pick the branch, choose folder `/ (root)`, and click **Save**.
2. Open `https://manish70945656555.github.io/100-days-of-machine-learning/bawal-tech-office/`.
3. Install it:
   - **Windows/Mac (Chrome or Edge):** click the install icon in the address bar, or go to menu → *Cast, save and share* → *Install page as app*. Right-click the taskbar icon and choose *Pin to taskbar*.
   - **Android (Chrome):** menu → *Add to Home screen* → *Install*.
   - **iPhone (Safari):** Share → *Add to Home Screen*.

To change the icon, replace the PNG files in `icons/` and reinstall the app.

## AI Trends (YouTube)
The **AI Trends** page shows which AI topics got the most YouTube views in the last 7 days. It also lists the most-viewed AI videos and "rising keywords" that appear in many video titles. Click **Plan** next to a topic to add it to the Content Planner.

- It updates **automatically once a day**, the first time you open the app that day. It also re-checks when you come back to an app that was left open overnight. You can update it any time with **Refresh**.
- It needs a free **YouTube Data API v3** key. The app walks you through creating one, and the key is saved only in your browser.
- In **Settings** you can change the region (India by default), the language (Hindi or English) and the search keywords. Each keyword uses 100 of the 10,000 free YouTube units per day.
- Arrows show how each topic's rank changed since the previous day's update, and **NEW** marks topics that weren't in the top list before.
