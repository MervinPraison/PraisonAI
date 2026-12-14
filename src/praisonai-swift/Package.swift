// swift-tools-version: 5.9
import PackageDescription

let package = Package(
    name: "PraisonAI",
    platforms: [.macOS(.v12), .iOS(.v15)],
    products: [.library(name: "PraisonAI", targets: ["PraisonAI"])],
    targets: [
        .target(name: "PraisonAI"),
        .testTarget(name: "PraisonAITests", dependencies: ["PraisonAI"]),
    ]
)
