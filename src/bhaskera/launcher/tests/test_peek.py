

def test_the_page_policy_lets_the_viewer_show_pictures_sound_and_video():
    # the viewer shows media through blob: URLs; without them in the policy every picture fails to load
    from bhaskera.launcher.hub_guard import SECURITY_HEADERS
    csp = SECURITY_HEADERS["Content-Security-Policy"]
    assert "img-src data: blob:" in csp and "media-src blob:" in csp


def test_the_tab_icon_is_a_whole_attribute():
    # the icon's SVG once held double quotes inside href="...", which cut the address short and left the browser's default icon
    import re
    from bhaskera.launcher.hub_ui import INDEX_HTML
    m = re.search(r'<link\s+rel="icon"\s+href="([^"]*)"\s*/?>', INDEX_HTML)
    assert m and m.group(1).startswith("data:image/svg+xml,") and m.group(1).endswith("%3C/svg%3E")
