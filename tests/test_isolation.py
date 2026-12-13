from backend.app.config import settings


def test_tests_never_point_at_the_real_database():
    """Guard for tests/conftest.py: if this fails, a test run could write to the real database."""
    assert settings.DATABASE_URL.startswith("sqlite:///")
    assert "rescuemesh_pytest_unused.db" in settings.DATABASE_URL
