from api.utils import clean_text


def test_clean_text():
    html = "<p>Hello <b>World</b>\n<br>   This is <i>test</i></p>"

    assert clean_text(html) == "Hello World This is test"


def test_clean_text_drops_script_and_style_bodies():
    # Updated for "HTML cleaning has quality bugs": the regex cleaner kept the
    # bodies of <script> and <style> as indexed text.
    html = (
        "<html><head><style>body { color: red; }</style>"
        "<script>var tracking = 1; if (a < b) { go(); }</script></head>"
        "<body><p>Real prose</p><noscript>enable js</noscript></body></html>"
    )

    assert clean_text(html) == "Real prose"


def test_clean_text_decodes_entities():
    # Updated for "HTML cleaning has quality bugs": entities were left literal.
    html = "<p>Fish &amp; chips &lt;3 &#8212; caf&eacute;</p>"

    assert clean_text(html) == "Fish & chips <3 \u2014 caf\u00e9"


def test_clean_text_keeps_words_split_at_tag_boundaries():
    assert clean_text("<td>alpha</td><td>beta</td>") == "alpha beta"
