import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms
from typing import List, Dict, Tuple, Optional, Any
import numpy as np
import random
import json
import time
from dataclasses import dataclass, asdict
from pathlib import Path
import logging


# ============================================================================
# Configuration and Data Classes
# ============================================================================


@dataclass
class SearchSpaceConfig:
    """Configuration for the neural architecture search space."""

    min_layers: int = 2
    max_layers: int = 5
    min_units: int = 32
    max_units: int = 512
    available_activations: List[str] = None
    dropout_range: Tuple[float, float] = (0.0, 0.5)

    def __post_init__(self):
        """Validate configuration parameters."""
        if self.available_activations is None:
            self.available_activations = ["relu", "tanh", "sigmoid", "leaky_relu"]

        if self.min_layers > self.max_layers:
            raise ValueError("min_layers must be <= max_layers")
        if self.min_units > self.max_units:
            raise ValueError("min_units must be <= max_units")
        if not 0.0 <= self.dropout_range[0] <= self.dropout_range[1] <= 1.0:
            raise ValueError("dropout_range must be between 0 and 1")
        if self.min_layers < 1:
            raise ValueError("min_layers must be at least 1")


@dataclass
class TrainingConfig:
    """Configuration for model training."""

    batch_size: int = 128
    learning_rate: float = 0.001
    max_epochs: int = 10
    validation_split: float = 0.1
    early_stopping_patience: int = 3
    device: str = "cuda" if torch.cuda.is_available() else "cpu"

    def __post_init__(self):
        """Validate training configuration."""
        if self.batch_size < 1:
            raise ValueError("batch_size must be positive")
        if self.learning_rate <= 0:
            raise ValueError("learning_rate must be positive")
        if not 0.0 < self.validation_split < 1.0:
            raise ValueError("validation_split must be between 0 and 1")
        if self.early_stopping_patience < 1:
            raise ValueError("early_stopping_patience must be at least 1")


@dataclass
class NASConfig:
    """Configuration for Neural Architecture Search."""

    population_size: int = 20
    num_generations: int = 10
    mutation_rate: float = 0.3
    crossover_rate: float = 0.5
    tournament_size: int = 3
    elitism_count: int = 2

    def __post_init__(self):
        """Validate NAS configuration."""
        if self.population_size < 2:
            raise ValueError("population_size must be at least 2")
        if self.num_generations < 1:
            raise ValueError("num_generations must be at least 1")
        if not 0.0 <= self.mutation_rate <= 1.0:
            raise ValueError("mutation_rate must be between 0 and 1")
        if not 0.0 <= self.crossover_rate <= 1.0:
            raise ValueError("crossover_rate must be between 0 and 1")
        if self.tournament_size > self.population_size:
            raise ValueError("tournament_size cannot exceed population_size")
        if self.elitism_count >= self.population_size:
            raise ValueError("elitism_count must be less than population_size")


@dataclass
class Architecture:
    """Representation of a neural network architecture."""

    layer_sizes: List[int]
    activations: List[str]
    dropout_rates: List[float]
    fitness: float = 0.0
    accuracy: float = 0.0
    training_time: float = 0.0

    def __post_init__(self):
        """Validate architecture specification."""
        if len(self.layer_sizes) < 1:
            raise ValueError("Architecture must have at least one layer")
        if len(self.activations) != len(self.layer_sizes):
            raise ValueError("Number of activations must match number of layers")
        if len(self.dropout_rates) != len(self.layer_sizes):
            raise ValueError("Number of dropout rates must match number of layers")
        if any(size < 1 for size in self.layer_sizes):
            raise ValueError("All layer sizes must be positive")
        if any(not 0.0 <= rate <= 1.0 for rate in self.dropout_rates):
            raise ValueError("All dropout rates must be between 0 and 1")

    def to_dict(self) -> Dict[str, Any]:
        """Convert architecture to dictionary for serialization."""
        return asdict(self)


# ============================================================================
# Dynamic Neural Network Builder
# ============================================================================


class DynamicNeuralNetwork(nn.Module):
    """
    Dynamically constructed neural network based on architecture specification.
    """

    def __init__(
        self, architecture: Architecture, input_size: int = 784, num_classes: int = 10
    ):
        """
        Initialize the dynamic neural network.

        Args:
            architecture: Architecture specification defining the network structure
            input_size: Size of input features (default: 784 for MNIST)
            num_classes: Number of output classes (default: 10 for MNIST)

        Raises:
            ValueError: If architecture is invalid
        """
        super(DynamicNeuralNetwork, self).__init__()

        if not isinstance(architecture, Architecture):
            raise TypeError("architecture must be an Architecture instance")
        if input_size < 1 or num_classes < 1:
            raise ValueError("input_size and num_classes must be positive")

        self.architecture = architecture
        self.layers = nn.ModuleList()
        self.dropouts = nn.ModuleList()

        # Build the network layers
        prev_size = input_size
        for i, (layer_size, activation, dropout_rate) in enumerate(
            zip(
                architecture.layer_sizes,
                architecture.activations,
                architecture.dropout_rates,
            )
        ):
            # Add linear layer
            self.layers.append(nn.Linear(prev_size, layer_size))

            # Add dropout layer
            self.dropouts.append(nn.Dropout(p=dropout_rate))

            prev_size = layer_size

        # Output layer
        self.output_layer = nn.Linear(prev_size, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass through the network.

        Args:
            x: Input tensor of shape (batch_size, input_size)

        Returns:
            Output logits of shape (batch_size, num_classes)
        """
        # Flatten input if needed
        x = x.view(x.size(0), -1)

        # Pass through hidden layers
        for i, (layer, dropout) in enumerate(zip(self.layers, self.dropouts)):
            x = layer(x)
            x = self._apply_activation(x, self.architecture.activations[i])
            x = dropout(x)

        # Output layer (no activation)
        x = self.output_layer(x)
        return x

    def _apply_activation(self, x: torch.Tensor, activation: str) -> torch.Tensor:
        """
        Apply the specified activation function.

        Args:
            x: Input tensor
            activation: Name of activation function

        Returns:
            Activated tensor

        Raises:
            ValueError: If activation function is not supported
        """
        activation = activation.lower()

        if activation == "relu":
            return F.relu(x)
        elif activation == "tanh":
            return torch.tanh(x)
        elif activation == "sigmoid":
            return torch.sigmoid(x)
        elif activation == "leaky_relu":
            return F.leaky_relu(x, negative_slope=0.01)
        else:
            raise ValueError(f"Unsupported activation function: {activation}")


# ============================================================================
# Data Loading and Preparation
# ============================================================================


def setup_logging(log_file: str = "nas_log.txt") -> logging.Logger:
    """
    Set up logging configuration.

    Args:
        log_file: Path to log file

    Returns:
        Configured logger instance
    """
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(levelname)s - %(message)s",
        handlers=[logging.FileHandler(log_file), logging.StreamHandler()],
    )
    return logging.getLogger(__name__)


def load_mnist_data(
    batch_size: int, validation_split: float, data_dir: str = "./data"
) -> Tuple[DataLoader, DataLoader, DataLoader]:
    """
    Load and prepare MNIST dataset with train/validation/test splits.

    Args:
        batch_size: Batch size for data loaders
        validation_split: Fraction of training data to use for validation
        data_dir: Directory to store/load dataset

    Returns:
        Tuple of (train_loader, val_loader, test_loader)

    Raises:
        ValueError: If validation_split is not between 0 and 1
    """
    if not 0.0 < validation_split < 1.0:
        raise ValueError("validation_split must be between 0 and 1")

    # Define transforms
    transform = transforms.Compose(
        [
            transforms.ToTensor(),
            transforms.Normalize((0.1307,), (0.3081,)),  # MNIST mean and std
        ]
    )

    # Download and load datasets
    train_dataset = datasets.MNIST(
        root=data_dir, train=True, download=True, transform=transform
    )

    test_dataset = datasets.MNIST(
        root=data_dir, train=False, download=True, transform=transform
    )

    # Split training data into train and validation
    num_train = len(train_dataset)
    indices = list(range(num_train))
    np.random.shuffle(indices)

    split_idx = int(np.floor(validation_split * num_train))
    train_indices, val_indices = indices[split_idx:], indices[:split_idx]

    train_subset = Subset(train_dataset, train_indices)
    val_subset = Subset(train_dataset, val_indices)

    # Create data loaders
    train_loader = DataLoader(
        train_subset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=2,
        pin_memory=True,
    )

    val_loader = DataLoader(
        val_subset, batch_size=batch_size, shuffle=False, num_workers=2, pin_memory=True
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=2,
        pin_memory=True,
    )

    return train_loader, val_loader, test_loader


# ============================================================================
# Model Training and Evaluation
# ============================================================================


def train_epoch(
    model: nn.Module,
    train_loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    criterion: nn.Module,
    device: str,
) -> float:
    """
    Train model for one epoch.

    Args:
        model: Neural network model
        train_loader: Training data loader
        optimizer: Optimizer instance
        criterion: Loss function
        device: Device to train on ('cuda' or 'cpu')

    Returns:
        Average training loss for the epoch
    """
    model.train()
    total_loss = 0.0
    num_batches = 0

    for batch_idx, (data, target) in enumerate(train_loader):
        data, target = data.to(device), target.to(device)

        optimizer.zero_grad()
        output = model(data)
        loss = criterion(output, target)
        loss.backward()
        optimizer.step()

        total_loss += loss.item()
        num_batches += 1

    return total_loss / num_batches if num_batches > 0 else 0.0


def evaluate_model(
    model: nn.Module, data_loader: DataLoader, criterion: nn.Module, device: str
) -> Tuple[float, float]:
    """
    Evaluate model on given dataset.

    Args:
        model: Neural network model
        data_loader: Data loader for evaluation
        criterion: Loss function
        device: Device to evaluate on

    Returns:
        Tuple of (loss, accuracy)
    """
    model.eval()
    total_loss = 0.0
    correct = 0
    total = 0

    with torch.no_grad():
        for data, target in data_loader:
            data, target = data.to(device), target.to(device)
            output = model(data)

            loss = criterion(output, target)
            total_loss += loss.item()

            pred = output.argmax(dim=1, keepdim=True)
            correct += pred.eq(target.view_as(pred)).sum().item()
            total += target.size(0)

    avg_loss = total_loss / len(data_loader) if len(data_loader) > 0 else 0.0
    accuracy = 100.0 * correct / total if total > 0 else 0.0

    return avg_loss, accuracy


def train_and_evaluate_architecture(
    architecture: Architecture,
    train_loader: DataLoader,
    val_loader: DataLoader,
    config: TrainingConfig,
    logger: logging.Logger,
) -> Architecture:
    """
    Train and evaluate a given architecture.

    Args:
        architecture: Architecture to train
        train_loader: Training data loader
        val_loader: Validation data loader
        config: Training configuration
        logger: Logger instance

    Returns:
        Updated architecture with fitness, accuracy, and training time
    """
    start_time = time.time()

    try:
        # Create model
        model = DynamicNeuralNetwork(architecture).to(config.device)

        # Setup optimizer and loss
        optimizer = torch.optim.Adam(model.parameters(), lr=config.learning_rate)
        criterion = nn.CrossEntropyLoss()

        # Training loop with early stopping
        best_val_accuracy = 0.0
        patience_counter = 0

        for epoch in range(config.max_epochs):
            # Train
            train_loss = train_epoch(
                model, train_loader, optimizer, criterion, config.device
            )

            # Validate
            val_loss, val_accuracy = evaluate_model(
                model, val_loader, criterion, config.device
            )

            # Early stopping check
            if val_accuracy > best_val_accuracy:
                best_val_accuracy = val_accuracy
                patience_counter = 0
            else:
                patience_counter += 1

            if patience_counter >= config.early_stopping_patience:
                logger.info(f"Early stopping at epoch {epoch + 1}")
                break

        # Calculate fitness (can be customized)
        # Here we use validation accuracy as fitness
        architecture.fitness = best_val_accuracy
        architecture.accuracy = best_val_accuracy
        architecture.training_time = time.time() - start_time

        logger.info(
            f"Architecture trained - Accuracy: {architecture.accuracy:.2f}%, "
            f"Time: {architecture.training_time:.2f}s"
        )

    except Exception as e:
        logger.error(f"Error training architecture: {str(e)}")
        architecture.fitness = 0.0
        architecture.accuracy = 0.0
        architecture.training_time = time.time() - start_time

    return architecture


# ============================================================================
# Architecture Generation and Mutation
# ============================================================================


def generate_random_architecture(search_space: SearchSpaceConfig) -> Architecture:
    """
    Generate a random architecture within the search space.

    Args:
        search_space: Search space configuration

    Returns:
        Randomly generated architecture
    """
    num_layers = random.randint(search_space.min_layers, search_space.max_layers)

    layer_sizes = [
        random.randint(search_space.min_units, search_space.max_units)
        for _ in range(num_layers)
    ]

    activations = [
        random.choice(search_space.available_activations) for _ in range(num_layers)
    ]

    dropout_rates = [
        random.uniform(search_space.dropout_range[0], search_space.dropout_range[1])
        for _ in range(num_layers)
    ]

    return Architecture(
        layer_sizes=layer_sizes, activations=activations, dropout_rates=dropout_rates
    )


def mutate_architecture(
    architecture: Architecture, search_space: SearchSpaceConfig, mutation_rate: float
) -> Architecture:
    """
    Mutate an architecture with given probability.

    Args:
        architecture: Architecture to mutate
        search_space: Search space configuration
        mutation_rate: Probability of mutation

    Returns:
        Mutated architecture (new instance)
    """
    # Create a copy
    new_arch = Architecture(
        layer_sizes=architecture.layer_sizes.copy(),
        activations=architecture.activations.copy(),
        dropout_rates=architecture.dropout_rates.copy(),
    )

    # Mutate number of layers (add or remove)
    if random.random() < mutation_rate:
        if (
            len(new_arch.layer_sizes) > search_space.min_layers
            and random.random() < 0.5
        ):
            # Remove a layer
            idx = random.randint(0, len(new_arch.layer_sizes) - 1)
            new_arch.layer_sizes.pop(idx)
            new_arch.activations.pop(idx)
            new_arch.dropout_rates.pop(idx)
        elif len(new_arch.layer_sizes) < search_space.max_layers:
            # Add a layer
            idx = random.randint(0, len(new_arch.layer_sizes))
            new_arch.layer_sizes.insert(
                idx, random.randint(search_space.min_units, search_space.max_units)
            )
            new_arch.activations.insert(
                idx, random.choice(search_space.available_activations)
            )
            new_arch.dropout_rates.insert(
                idx,
                random.uniform(
                    search_space.dropout_range[0], search_space.dropout_range[1]
                ),
            )

    # Mutate layer sizes
    for i in range(len(new_arch.layer_sizes)):
        if random.random() < mutation_rate:
            new_arch.layer_sizes[i] = random.randint(
                search_space.min_units, search_space.max_units
            )

    # Mutate activations
    for i in range(len(new_arch.activations)):
        if random.random() < mutation_rate:
            new_arch.activations[i] = random.choice(search_space.available_activations)

    # Mutate dropout rates
    for i in range(len(new_arch.dropout_rates)):
        if random.random() < mutation_rate:
            new_arch.dropout_rates[i] = random.uniform(
                search_space.dropout_range[0], search_space.dropout_range[1]
            )

    return new_arch


def crossover_architectures(
    parent1: Architecture, parent2: Architecture
) -> Tuple[Architecture, Architecture]:
    """
    Perform crossover between two parent architectures.

    Args:
        parent1: First parent architecture
        parent2: Second parent architecture

    Returns:
        Tuple of two offspring architectures
    """
    # Use the shorter parent as base for offspring 1
    if len(parent1.layer_sizes) <= len(parent2.layer_sizes):
        shorter, longer = parent1, parent2
    else:
        shorter, longer = parent2, parent1

    # Single-point crossover
    crossover_point = random.randint(0, len(shorter.layer_sizes))

    offspring1_layers = (
        shorter.layer_sizes[:crossover_point]
        + longer.layer_sizes[crossover_point : len(shorter.layer_sizes)]
    )
    offspring1_activations = (
        shorter.activations[:crossover_point]
        + longer.activations[crossover_point : len(shorter.activations)]
    )
    offspring1_dropout = (
        shorter.dropout_rates[:crossover_point]
        + longer.dropout_rates[crossover_point : len(shorter.dropout_rates)]
    )

    offspring2_layers = (
        longer.layer_sizes[:crossover_point] + shorter.layer_sizes[crossover_point:]
    )
    offspring2_activations = (
        longer.activations[:crossover_point] + shorter.activations[crossover_point:]
    )
    offspring2_dropout = (
        longer.dropout_rates[:crossover_point] + shorter.dropout_rates[crossover_point:]
    )

    offspring1 = Architecture(
        layer_sizes=offspring1_layers,
        activations=offspring1_activations,
        dropout_rates=offspring1_dropout,
    )

    offspring2 = Architecture(
        layer_sizes=offspring2_layers,
        activations=offspring2_activations,
        dropout_rates=offspring2_dropout,
    )

    return offspring1, offspring2


# ============================================================================
# Evolutionary Algorithm Components
# ============================================================================


def tournament_selection(
    population: List[Architecture], tournament_size: int
) -> Architecture:
    """
    Select an architecture using tournament selection.

    Args:
        population: List of architectures
        tournament_size: Number of individuals in tournament

    Returns:
        Selected architecture

    Raises:
        ValueError: If tournament_size is invalid
    """
    if tournament_size < 1 or tournament_size > len(population):
        raise ValueError("Invalid tournament_size")

    tournament = random.sample(population, tournament_size)
    return max(tournament, key=lambda x: x.fitness)


def evolve_population(
    population: List[Architecture],
    search_space: SearchSpaceConfig,
    nas_config: NASConfig,
    logger: logging.Logger,
) -> List[Architecture]:
    """
    Evolve population to create next generation.

    Args:
        population: Current population
        search_space: Search space configuration
        nas_config: NAS configuration
        logger: Logger instance

    Returns:
        New population (next generation)
    """
    # Sort population by fitness
    population.sort(key=lambda x: x.fitness, reverse=True)

    # Elitism: keep top individuals
    new_population = population[: nas_config.elitism_count]

    # Generate rest of population
    while len(new_population) < nas_config.population_size:
        # Selection
        parent1 = tournament_selection(population, nas_config.tournament_size)
        parent2 = tournament_selection(population, nas_config.tournament_size)

        # Crossover
        if random.random() < nas_config.crossover_rate:
            offspring1, offspring2 = crossover_architectures(parent1, parent2)
        else:
            offspring1, offspring2 = parent1, parent2

        # Mutation
        offspring1 = mutate_architecture(
            offspring1, search_space, nas_config.mutation_rate
        )
        offspring2 = mutate_architecture(
            offspring2, search_space, nas_config.mutation_rate
        )

        new_population.extend([offspring1, offspring2])

    # Trim to population size
    new_population = new_population[: nas_config.population_size]

    logger.info(f"New generation created with {len(new_population)} individuals")

    return new_population


# ============================================================================
# Main Neural Architecture Search Function
# ============================================================================


def run_neural_architecture_search(
    search_space: SearchSpaceConfig,
    training_config: TrainingConfig,
    nas_config: NASConfig,
    output_dir: str = "./nas_results",
) -> Dict[str, Any]:
    """
    Run the complete Neural Architecture Search process.

    Args:
        search_space: Search space configuration
        training_config: Training configuration
        nas_config: NAS configuration
        output_dir: Directory to save results

    Returns:
        Dictionary containing search results and best architecture

    Raises:
        Exception: If search process fails
    """
    # Setup
    logger = setup_logging(f"{output_dir}/nas_log.txt")
    Path(output_dir).mkdir(parents=True, exist_ok=True)

    logger.info("=" * 80)
    logger.info("Starting Neural Architecture Search")
    logger.info("=" * 80)
    logger.info(f"Search Space: {search_space}")
    logger.info(f"Training Config: {training_config}")
    logger.info(f"NAS Config: {nas_config}")

    try:
        # Load data
        logger.info("Loading MNIST dataset...")
        train_loader, val_loader, test_loader = load_mnist_data(
            training_config.batch_size, training_config.validation_split
        )
        logger.info(
            f"Data loaded - Train batches: {len(train_loader)}, "
            f"Val batches: {len(val_loader)}, Test batches: {len(test_loader)}"
        )

        # Initialize population
        logger.info(
            f"Generating initial population of {nas_config.population_size} architectures..."
        )
        population = [
            generate_random_architecture(search_space)
            for _ in range(nas_config.population_size)
        ]

        # Track best architecture across all generations
        best_architecture = None
        best_fitness = 0.0
        history = []

        # Evolution loop
        for generation in range(nas_config.num_generations):
            logger.info("=" * 80)
            logger.info(f"Generation {generation + 1}/{nas_config.num_generations}")
            logger.info("=" * 80)

            # Evaluate population
            for idx, architecture in enumerate(population):
                logger.info(f"Training architecture {idx + 1}/{len(population)}...")
                architecture = train_and_evaluate_architecture(
                    architecture, train_loader, val_loader, training_config, logger
                )
                population[idx] = architecture

                # Update best architecture
                if architecture.fitness > best_fitness:
                    best_fitness = architecture.fitness
                    best_architecture = architecture
                    logger.info(
                        f"New best architecture found! Fitness: {best_fitness:.2f}%"
                    )

            # Log generation statistics
            fitnesses = [arch.fitness for arch in population]
            avg_fitness = np.mean(fitnesses)
            max_fitness = np.max(fitnesses)
            min_fitness = np.min(fitnesses)

            gen_stats = {
                "generation": generation + 1,
                "avg_fitness": float(avg_fitness),
                "max_fitness": float(max_fitness),
                "min_fitness": float(min_fitness),
                "best_overall_fitness": float(best_fitness),
            }
            history.append(gen_stats)

            logger.info(f"Generation {generation + 1} Statistics:")
            logger.info(f"  Average Fitness: {avg_fitness:.2f}%")
            logger.info(f"  Max Fitness: {max_fitness:.2f}%")
            logger.info(f"  Min Fitness: {min_fitness:.2f}%")
            logger.info(f"  Best Overall: {best_fitness:.2f}%")

            # Evolve population (except for last generation)
            if generation < nas_config.num_generations - 1:
                population = evolve_population(
                    population, search_space, nas_config, logger
                )

        # Final evaluation on test set
        logger.info("=" * 80)
        logger.info("Evaluating best architecture on test set...")
        logger.info("=" * 80)

        if best_architecture is not None:
            model = DynamicNeuralNetwork(best_architecture).to(training_config.device)
            optimizer = torch.optim.Adam(
                model.parameters(), lr=training_config.learning_rate
            )
            criterion = nn.CrossEntropyLoss()

            # Retrain on full training set
            logger.info("Retraining best architecture on full training set...")
            for epoch in range(training_config.max_epochs):
                train_loss = train_epoch(
                    model, train_loader, optimizer, criterion, training_config.device
                )

            # Test evaluation
            test_loss, test_accuracy = evaluate_model(
                model, test_loader, criterion, training_config.device
            )

            logger.info(f"Test Accuracy: {test_accuracy:.2f}%")
            logger.info(f"Test Loss: {test_loss:.4f}")

            # Save results
            results = {
                "best_architecture": best_architecture.to_dict(),
                "test_accuracy": float(test_accuracy),
                "test_loss": float(test_loss),
                "history": history,
                "search_space": asdict(search_space),
                "training_config": asdict(training_config),
                "nas_config": asdict(nas_config),
            }

            results_file = f"{output_dir}/nas_results.json"
            with open(results_file, "w") as f:
                json.dump(results, f, indent=2)

            logger.info(f"Results saved to {results_file}")

            # Save best model
            model_file = f"{output_dir}/best_model.pt"
            torch.save(model.state_dict(), model_file)
            logger.info(f"Best model saved to {model_file}")

            logger.info("=" * 80)
            logger.info("Neural Architecture Search Complete!")
            logger.info("=" * 80)

            return results
        else:
            raise Exception("No valid architecture found during search")

    except Exception as e:
        logger.error(f"Error during NAS: {str(e)}")
        raise


# ============================================================================
# Main Execution
# ============================================================================


def main():
    """Main execution function."""
    # Set random seeds for reproducibility
    torch.manual_seed(42)
    np.random.seed(42)
    random.seed(42)

    # Configure search
    search_space = SearchSpaceConfig(
        min_layers=2,
        max_layers=4,
        min_units=64,
        max_units=256,
        available_activations=["relu", "tanh", "leaky_relu"],
        dropout_range=(0.1, 0.4),
    )

    training_config = TrainingConfig(
        batch_size=128,
        learning_rate=0.001,
        max_epochs=5,
        validation_split=0.15,
        early_stopping_patience=2,
    )

    nas_config = NASConfig(
        population_size=10,
        num_generations=5,
        mutation_rate=0.3,
        crossover_rate=0.6,
        tournament_size=3,
        elitism_count=2,
    )

    # Run NAS
    results = run_neural_architecture_search(
        search_space=search_space,
        training_config=training_config,
        nas_config=nas_config,
        output_dir="./nas_results",
    )

    # Print summary
    print("\n" + "=" * 80)
    print("NEURAL ARCHITECTURE SEARCH SUMMARY")
    print("=" * 80)
    print(f"\nBest Architecture Found:")
    print(f"  Layers: {results['best_architecture']['layer_sizes']}")
    print(f"  Activations: {results['best_architecture']['activations']}")
    print(
        f"  Dropout Rates: {[f'{x:.3f}' for x in results['best_architecture']['dropout_rates']]}"
    )
    print(f"\nPerformance:")
    print(f"  Validation Accuracy: {results['best_architecture']['accuracy']:.2f}%")
    print(f"  Test Accuracy: {results['test_accuracy']:.2f}%")
    print(f"  Training Time: {results['best_architecture']['training_time']:.2f}s")
    print("\n" + "=" * 80)


if __name__ == "__main__":
    main()
