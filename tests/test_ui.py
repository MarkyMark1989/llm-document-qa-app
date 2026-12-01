from streamlit.testing.v1 import AppTest


def _app():
    import json

    from llmapp.backends import Backend
    from llmapp.ui import run_app

    class Fake(Backend):
        label = "fake"

        def chat(self, messages, json_mode=False, temperature=0.2):
            if json_mode:
                return json.dumps({"abbreviations": []})
            return "Hello from the fake model."

    run_app(lambda: Fake(model="fake"))


def test_answer_survives_a_rerun():
    at = AppTest.from_function(_app, default_timeout=30).run()
    at.text_input[0].input("Who are you?")
    at.button[0].click().run()
    assert "Hello from the fake model." in [m.value for m in at.markdown]
    at.run()  # e.g. a download click or any other widget interaction
    assert "Hello from the fake model." in [m.value for m in at.markdown]


def test_question_required():
    at = AppTest.from_function(_app, default_timeout=30).run()
    at.button[0].click().run()
    assert at.warning[0].value == "Type a question first."
