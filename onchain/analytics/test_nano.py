import unittest

from onchain.analytics.analytics_tools import (
    CandleInterval,
    PREFERRED_TOKEN_IDS,
    get_coingecko_id,
    get_coingecko_price_data,
)


class TestNanoAnalytics(unittest.TestCase):
    """Nano (XNO) support in the CoinGecko analytics tools."""

    def test_xno_resolves_to_nano(self):
        """XNO and the older NANO ticker both resolve to the CoinGecko ID nano"""
        self.assertEqual(PREFERRED_TOKEN_IDS["xno"], "nano")
        self.assertEqual(PREFERRED_TOKEN_IDS["nano"], "nano")

        for symbol in ("XNO", "xno", "NANO", "nano"):
            token_id, warning = get_coingecko_id(symbol)
            self.assertEqual(token_id, "nano")
            self.assertIsNone(warning)

    def test_xno_price_history(self):
        """Fetch Nano price history by its ticker XNO"""
        xno_history = get_coingecko_price_data(
            token_symbol="XNO",
            candle_interval=CandleInterval.DAY,
            num_candles=30,
        )

        self.assertIsNotNone(xno_history)
        self.assertIn("data", xno_history)
        self.assertEqual(xno_history["token_symbol"], "XNO")
        self.assertNotIn("warning", xno_history)

        data = xno_history.get("data", [])
        self.assertTrue(isinstance(data, list))
        self.assertTrue(len(data) > 0)


if __name__ == "__main__":
    unittest.main()
