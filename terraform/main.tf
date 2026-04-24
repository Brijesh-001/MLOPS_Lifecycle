provider "azurerm" {
  features {}
}

resource "azurerm_resource_group" "ml_rg" {
  name     = "mlops-resources"
  location = "East US"
}

resource "azurerm_container_group" "ml_cg" {
  name                = "mlops-container-group"
  location            = azurerm_resource_group.ml_rg.location
  resource_group_name = azurerm_resource_group.ml_rg.name
  ip_address_type     = "Public"
  dns_name_label      = "mlops-aci"
  os_type             = "Linux"

  container {
    name   = "mlops-streamlit"
    image  = "mobile-price-predictor:latest"
    cpu    = "1"
    memory = "1.5"

    ports {
      port     = 8501
      protocol = "TCP"
    }
  }
}
