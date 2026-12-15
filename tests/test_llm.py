from types import SimpleNamespace

from doculens.llm import LlmInvoice, extract_with_claude


class FakeMessages:
    def __init__(self, parsed):
        self.parsed = parsed
        self.kwargs = None

    def parse(self, **kwargs):
        self.kwargs = kwargs
        return SimpleNamespace(
            model=kwargs["model"],
            stop_reason="end_turn",
            parsed_output=self.parsed,
            usage=SimpleNamespace(input_tokens=1000, output_tokens=200),
        )


def test_extract_with_claude_maps_fields_and_cost():
    parsed = LlmInvoice(rfc_emisor="AAA010101AA1", total="116.00")
    fake = FakeMessages(parsed)
    client = SimpleNamespace(beta=SimpleNamespace(messages=fake))
    r = extract_with_claude("texto", model="claude-opus-5-5", client=client)
    assert r.fields.rfc_emisor == "AAA010101AA1" and r.fields.total == "116.00"
    assert abs(r.cost_usd - (1000 * 4 + 200 * 20) / 1e6) < 1e-12
    assert fake.kwargs["output_format"] is LlmInvoice
