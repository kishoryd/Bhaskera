

def test_the_page_policy_lets_the_viewer_show_pictures_sound_and_video():
    # the viewer shows media through blob: URLs; without them in the policy every picture fails to load
    from bhaskera.launcher.hub_guard import SECURITY_HEADERS
    csp = SECURITY_HEADERS["Content-Security-Policy"]
    assert "img-src data: blob:" in csp and "media-src blob:" in csp
