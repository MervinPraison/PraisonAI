# Update the bundled connector catalog

The MCP wheel ships `connector-presets.json` for offline catalog reads. Its source is the [PraisonAI-Connectors repository](https://github.com/MervinPraison/PraisonAI-Connectors).

The current snapshot was generated from commit `95159c69c10ac2e0e98974f89ca11e1bfb3073d4`. Its SHA-256 is `c7ca9f63e48268f8111dd19171143ba0573f57f1c8b99afa6cce11958ca08e59`.

For an update, build `catalog.json` at a reviewed connector commit or download it from the release and check its SHA-256. Copy it to `connector-presets.json`, update the recorded commit and checksum, and run the connector CLI tests. Verify the snapshot is present in a clean wheel.

To roll back a snapshot, restore the previous reviewed catalog in a new package release. Use the vendor documentation when a provider retires an endpoint.
