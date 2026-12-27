# Edge Vision — Owner User Guide

## Starting & Stopping
1. Run `start.bat` to launch:
   - Dashboard: `http://localhost:8000`
   - Mobile HTTPS Pairing: `https://<your-wifi-ip>:8443`
2. Run `stop.bat` to stop running Edge Vision processes cleanly.

## Connecting Your Phone (QR Pairing)
1. Connect your phone and laptop to the **same Wi-Fi network**.
2. Open **Cameras & QR** in the dashboard and click **Generate QR**.
3. Scan the QR code with your phone camera.
4. On the first visit, your phone browser warns about the local self-signed certificate — tap **Advanced → Proceed** (or download the cert via **Download Local TLS Cert** and trust it in Android/iOS Settings).
5. Select **Rear Camera**, resolution (`640×480` recommended for speed), and tap **Start Camera**.
6. Allow TCP ports **8443** and **8000** in Windows Defender Firewall on your Private Wi-Fi profile if the page does not load.

## Reading Color-Coded Overlays
- **Blue**: Person
- **Yellow**: Mobile Phone
- **Red**: Medicine / Bottle / Product
- **Purple**: Bag / Backpack / Handbag
- **Green**: Cash / Drawer
- **Cyan**: Other detected objects

## Uploaded Video Analysis & Playback
1. Go to **Video Analysis** and upload an `.mp4` or `.webm` file.
2. Wait for progress to reach `100%` (4K videos are automatically downscaled to analysis resolution for fast processing).
3. Click **Play + Overlays** to watch the original video with synchronized bounding boxes, track IDs, playback speed control, object filter, and click-to-jump event markers.

## Printing Business Reports
Go to **Settings & Reports** and click **Printable Report (PDF)** (opens a clean report ready for `Ctrl+P → Save as PDF`) or **Export Events CSV**.
