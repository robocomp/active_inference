def pytest_configure(config):
    config.addinivalue_line("markers", "live: needs network/services; run with CLASS_GEN_LIVE=1")
