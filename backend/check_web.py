"""Run the mobile browser workflow through Flask's in-process test client."""

import csv
import base64
import io
import os
from pathlib import Path

from playwright.sync_api import expect, sync_playwright
from PIL import Image

from app import app

ROOT = Path(__file__).resolve().parent


def main():
    with (ROOT / "data/manifest.csv").open(encoding="utf-8", newline="") as handle:
        photos = {row["id"]: row for row in csv.DictReader(handle)}
    with (ROOT / "artifacts/split.csv").open(encoding="utf-8", newline="") as handle:
        sample = next(photos[row["file_id"]] for row in csv.DictReader(handle)
                      if row["split"] == "test" and photos[row["file_id"]]["status"] == "ok")
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch(
            channel=os.getenv("SCREEN_BROWSER", "msedge"), headless=True,
            args=["--disable-gpu", "--disable-background-networking"],
        )
        page = browser.new_page(viewport={"width": 390, "height": 844}, is_mobile=True,
                                has_touch=True, device_scale_factor=1)
        errors = []
        page.on("pageerror", lambda error: errors.append(str(error)))
        client = app.test_client()

        def serve(route):
            request = route.request
            target = request.url.removeprefix("http://screening.test")
            response = client.open(target, method=request.method, data=request.post_data_buffer,
                                   content_type=request.headers.get("content-type"))
            route.fulfill(status=response.status_code, content_type=response.content_type,
                          body=response.data)

        page.route("http://screening.test/**", serve)
        page.goto("http://screening.test/", wait_until="networkidle")
        expect(page.locator(".welcome-cultivars")).to_contain_text("กข6")
        expect(page.locator(".welcome-cultivars")).to_contain_text("หอมมะลิ 105")
        start = page.get_by_role("link", name="เริ่มตรวจข้าว")
        expect(start).to_be_in_viewport()
        assert start.bounding_box()["height"] >= 52
        page.screenshot(path=str(ROOT / "artifacts/welcome-mobile.png"), full_page=True)
        page.get_by_role("link", name="เริ่มตรวจข้าว").click()
        expect(page).to_have_url("http://screening.test/scan")
        expect(page.get_by_role("heading", level=1)).to_be_visible()
        button = page.locator("#screen")
        expect(button).to_be_disabled()
        assert page.evaluate("document.documentElement.scrollWidth") == 390
        page.locator("#file").set_input_files(str(ROOT / sample["path"]))
        expect(page.locator("#photo-preview")).to_be_visible()
        expect(button).to_be_enabled()
        with page.expect_response(lambda response: response.url.endswith("/api/screen")) as reply:
            button.click()
        assert reply.value.ok
        grains = reply.value.json()["grains"]
        assert grains
        expect(page.locator("#rows tr")).to_have_count(len(grains))
        expect(page.locator(".mark")).to_have_count(len(grains))
        expect(page.locator("#markers .mark").first).to_contain_text("·")
        expect(page.get_by_text("ทำไมผลถึงไม่แน่ใจ")).to_have_count(0)
        total = sum(int(page.locator(f"#total-{label}").inner_text())
                    for label in ("rd6", "kdml105", "uncertain"))
        assert total == len(grains)
        first = page.locator(".grain-number").first
        first.click()
        expect(first).to_have_attribute("aria-pressed", "true")
        expect(page.locator(".mark.active")).to_have_count(1)
        page.screenshot(path=str(ROOT / "artifacts/mobile-preview.png"), full_page=True)
        first.click()
        expect(page.locator(".mark.active")).to_have_count(0)
        recorded = page.evaluate("""async () => {
            const canvas = document.createElement("canvas");
            canvas.width = canvas.height = 320;
            const ctx = canvas.getContext("2d");
            const photo = document.querySelector("#photo-preview");
            await photo.decode();
            ctx.drawImage(photo, 0, 0, 320, 320);
            const stream = canvas.captureStream(15);
            const recorder = new MediaRecorder(stream, {mimeType: "video/webm;codecs=vp8"});
            const chunks = [];
            recorder.ondataavailable = event => chunks.push(event.data);
            const finished = new Promise(resolve => { recorder.onstop = resolve; });
            recorder.start();
            const redraw = setInterval(() => ctx.drawImage(photo, 0, 0, 320, 320), 70);
            await new Promise(resolve => setTimeout(resolve, 450));
            recorder.stop();
            await finished;
            clearInterval(redraw);
            stream.getTracks().forEach(track => track.stop());
            return Array.from(new Uint8Array(await new Blob(chunks).arrayBuffer()));
        }""")
        for selector in ("#video-file", "#record-video"):
            page.locator(selector).set_input_files(
                {"name": "paddy.webm", "mimeType": "video/webm", "buffer": bytes(recorded)}
            )
            frame = page.locator("#capture-frame")
            expect(frame).to_be_enabled()
            frame.click()
            expect(button).to_be_enabled()
            with page.expect_response(lambda response: response.url.endswith("/api/screen")) as reply:
                button.click()
            assert reply.value.ok and reply.value.json()["grains"], (selector, reply.value.json())
        camera_image = io.BytesIO()
        with Image.open(ROOT / sample["path"]) as source:
            source.convert("RGB").resize((360, 360)).save(camera_image, "JPEG", quality=90)
        frame_url = "data:image/jpeg;base64," + base64.b64encode(camera_image.getvalue()).decode()
        page.evaluate("""async frameUrl => {
            const canvas = document.createElement("canvas");
            canvas.width = canvas.height = 360;
            const ctx = canvas.getContext("2d");
            const photo = new Image();
            photo.src = frameUrl;
            await photo.decode();
            window.testCameraPhoto = photo;
            const redraw = () => ctx.drawImage(photo, 0, 0, canvas.width, canvas.height);
            redraw();
            Object.defineProperty(navigator, "mediaDevices", {configurable: true, value: {
                getUserMedia: async () => {
                    const stream = canvas.captureStream(15);
                    const timer = setInterval(redraw, 80);
                    window.testCamera = {stream, timer};
                    return stream;
                }
            }});
        }""", frame_url)
        live_requests = []
        page.on("request", lambda req: live_requests.append(req) if req.url.endswith("/api/screen") else None)
        page.locator("#open-camera").click()
        expect(frame).to_be_enabled()
        expect(page.locator("#live-badge")).to_be_visible()
        expect(page.locator("#live-markers .mark").first).to_contain_text("·")
        with page.expect_response(lambda response: response.url.endswith("/api/screen")):
            pass
        assert len(live_requests) >= 2
        page.screenshot(path=str(ROOT / "artifacts/live-camera-preview.png"), full_page=True)
        toggle = page.locator("#toggle-live")
        toggle.click()
        expect(page.locator("#live-badge")).to_be_hidden()
        count = len(live_requests)
        page.wait_for_timeout(850)
        assert len(live_requests) == count
        toggle.click()
        expect(page.locator("#live-markers .mark").first).to_contain_text("·")
        expect(page.locator("#open-camera")).to_have_text("ถ่ายเฟรม")
        page.locator("#open-camera").click()
        expect(button).to_be_enabled()
        assert page.evaluate("""() => {
            clearInterval(window.testCamera.timer);
            return window.testCamera.stream.getTracks().every(track => track.readyState === "ended");
        }""")
        page.locator("#open-camera").click()
        record_button = page.locator("#record-camera")
        expect(record_button).to_be_visible()
        record_button.click()
        expect(page.locator("#status")).to_contain_text("กำลังบันทึกวิดีโอ")
        page.wait_for_function("document.querySelector('#video-preview').currentTime > 0.35")
        record_button.click()
        expect(page.locator("#close-camera")).to_have_text("ปิดวิดีโอ")
        expect(frame).to_be_enabled()
        frame.click()
        expect(button).to_be_enabled()
        page.evaluate("clearInterval(window.testCamera.timer)")
        blank = io.BytesIO()
        Image.new("RGB", (400, 400), (190, 190, 190)).save(blank, format="PNG")
        page.locator("#file").set_input_files(
            {"name": "blank.png", "mimeType": "image/png", "buffer": blank.getvalue()}
        )
        expect(button).to_be_enabled()
        button.click()
        expect(page.locator("#count")).to_contain_text("0 เมล็ด")
        expect(page.locator(".mark")).to_have_count(0)
        page.locator("#file").set_input_files({"name": "broken.jpg", "mimeType": "image/jpeg", "buffer": b"broken"})
        expect(page.locator("#status")).to_contain_text("เปิดภาพไม่ได้")
        expect(button).to_be_disabled()
        page.locator('[data-scan-mode="batch"]').click()
        expect(page.locator(".batch-example")).to_be_visible()
        page.locator("#file").set_input_files(str(ROOT / "static/multi-grain-example.jpg"))
        expect(button).to_be_enabled()
        with page.expect_response(lambda response: response.url.endswith("/api/screen")) as reply:
            button.click()
        payload = reply.value.json()
        assert reply.value.ok and payload["mode"] == "batch", payload
        assert len(payload["grains"]) == 9, payload
        expect(page.locator("#count")).to_contain_text("9 เมล็ด")
        expect(page.locator(".mark")).to_have_count(9)
        expect(page.locator("#markers .mark-variety:visible")).to_have_count(9)
        page.locator(".grain-number").first.click()
        expect(page.locator(".mark.active .mark-variety")).to_be_visible()
        page.screenshot(path=str(ROOT / "artifacts/multi-grain-mobile.png"), full_page=True)
        page.locator("#grain-filter").select_option("uncertain")
        for row in page.locator("#rows tr:visible").all():
            assert "uncertain" in (row.get_attribute("data-condition"),row.get_attribute("data-variety"))
        batch_url = "data:image/jpeg;base64," + base64.b64encode(
            (ROOT / "static/multi-grain-example.jpg").read_bytes()
        ).decode()
        await_decode = "async url => { window.testCameraPhoto.src = url; await window.testCameraPhoto.decode(); }"
        page.evaluate(await_decode, batch_url)
        page.locator("#open-camera").click()
        expect(page.locator("#live-markers .mark")).to_have_count(9)
        expect(page.locator("#live-markers .mark-variety:visible")).to_have_count(9)
        page.locator("#close-camera").click()
        page.evaluate("clearInterval(window.testCamera.timer)")
        assert not errors, errors
        desktop = browser.new_page(viewport={"width": 1440, "height": 900})
        desktop.route("http://screening.test/**", serve)
        desktop.goto("http://screening.test/", wait_until="networkidle")
        expect(desktop.get_by_role("link", name="เริ่มตรวจข้าว")).to_be_in_viewport()
        desktop.screenshot(path=str(ROOT / "artifacts/welcome-desktop.png"), full_page=True)
        desktop.get_by_role("link", name="เริ่มตรวจข้าว").click()
        expect(desktop).to_have_url("http://screening.test/scan")
        assert desktop.locator(".sample img:visible").evaluate("(img) => img.complete && img.naturalWidth > 0")
        assert desktop.evaluate("document.documentElement.scrollWidth") == 1440
        assert desktop.locator(".source").bounding_box()["x"] < desktop.locator(".output").bounding_box()["x"]
        desktop.screenshot(path=str(ROOT / "artifacts/desktop-preview.png"), full_page=True)
        desktop.locator("#file").set_input_files(str(ROOT / sample["path"]))
        desktop.locator("#screen").click()
        expect(desktop.locator("#results")).to_be_visible()
        desktop.screenshot(path=str(ROOT / "artifacts/desktop-results.png"), full_page=True)
        desktop.locator('[data-scan-mode="batch"]').click()
        desktop.locator("#file").set_input_files(str(ROOT / "static/multi-grain-example.jpg"))
        desktop.locator("#screen").click()
        expect(desktop.locator("#count")).to_contain_text("9 เมล็ด")
        desktop.screenshot(path=str(ROOT / "artifacts/multi-grain-desktop.png"), full_page=True)
        desktop.get_by_role("link", name="คัดข้าว หน้าแรก").click()
        expect(desktop).to_have_url("http://screening.test/")
        browser.close()
    print("PASS: static and live cultivar labels, continuous camera frames, pause, record, and mobile/desktop")


if __name__ == "__main__":
    main()
